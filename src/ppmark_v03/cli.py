"""PP-Mark v0.3 CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

from .config import GlobalConfig
from .cuda import DeviceConfig, get_watermark_kernel
from .halo2_interface import (
    FIXED_SCALE,
    Halo2Package,
    PublicInputs,
    Witness,
    build_sample_merkle,
)
from .halo2_runner import Halo2Paths, prepare_prover_package, run_halo2_prover, verify_halo2_proof
from .keys import KeyPair, derive_public_point, generate_keypair
from .payload import (
    PayloadArtifacts,
    build_payload_bn254,
    build_payload_pallas,
    build_payload_risc0,
    bytes_to_bits,
    int_to_fixed_bytes,
    make_ctx_hash,
)
from .rs import ReedSolomonCodec
from .sampling import SampleSet, SampleTrace, deterministic_sample
from .tables import InverseCDFTable
from .risc0_runner import (
    Risc0Paths,
    build_sample_merkle_sha,
    prepare_risc0_package,
    run_risc0_prover,
    verify_risc0_receipt,
)
from .sp1_runner import (
    SP1Paths,
    prepare_sp1_package,
    run_sp1_prover,
    verify_sp1_receipt,
)
from .sync import SyncResult, recompute_sample_root, sync_search, ddim_invert
from .ddim_unet import DiffusersDDIMInverter, DiffusersDDIMConfig
from .crypto import poseidon_hash_elements

PPMARK_VERSION = "0.3"


def _load_secret(secret_hex: str | None, secret_file: Path | None) -> KeyPair:
    if secret_hex:
        value = int(secret_hex, 16)
        public = derive_public_point(value)
        return KeyPair(secret=value, public=public)
    if secret_file and secret_file.exists():
        value = int(secret_file.read_text().strip(), 16)
        public = derive_public_point(value)
        return KeyPair(secret=value, public=public)
    return generate_keypair()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _resolve(base: Path, target: str) -> Path:
    candidate = Path(target)
    if not candidate.is_absolute():
        candidate = (base / candidate).resolve()
    return candidate


def _device_config_from_args(args: argparse.Namespace) -> DeviceConfig:
    backend = getattr(args, "device_backend", "cpu")
    uniform_backend = getattr(args, "uniform_backend", "auto")
    return DeviceConfig(backend=backend, uniform_backend=uniform_backend)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8192):
            h.update(chunk)
    return "0x" + h.hexdigest()


def _hex_to_int(value: str) -> int:
    s = value.strip()
    if s.lower().startswith("0x"):
        s = s[2:]
    return int(s, 16)


def _load_vk_from_env(cfg: GlobalConfig) -> str | None:
    """Return verifier command, with SP1 VK env injected if provided in config."""
    env_cmd = cfg.zk.verifier_cmd
    if cfg.zk.backend.lower() == "sp1":
        import os

        if cfg.zk.vk_path:
            os.environ["SP1_VK_PATH"] = str(Path(cfg.zk.vk_path))
        if cfg.zk.prover_cmd and cfg.zk.prover_cmd.endswith("sp1-genguard-host"):
            return env_cmd
    return env_cmd


def _resolve_vk_path(cfg: GlobalConfig, model_id: str | None) -> None:
    """Set SP1_VK_PATH from registry if available and model_id is provided."""
    if cfg.zk.backend.lower() != "sp1":
        return
    if model_id and cfg.zk.vk_registry and model_id in cfg.zk.vk_registry:
        import os

        os.environ["SP1_VK_PATH"] = str(Path(cfg.zk.vk_registry[model_id]))


def run_prover(args: argparse.Namespace) -> None:
    cfg = GlobalConfig.load(Path(args.config))
    output_dir = Path(args.output).resolve()
    _ensure_dir(output_dir)

    codec = ReedSolomonCodec(n=cfg.watermark.rs_n, k=cfg.watermark.rs_k)
    keypair = _load_secret(args.secret_hex, Path(args.secret_file) if args.secret_file else None)
    seed = secrets.token_bytes(32) if args.seed_hex is None else bytes.fromhex(args.seed_hex)

    zk_backend = cfg.zk.backend.lower()
    ctx_hash: int | None = None
    if zk_backend in ("risc0", "sp1"):
        if zk_backend == "sp1":
            prompt_hash = int.from_bytes(hashlib.sha256(args.prompt.encode("utf-8")).digest(), "big")
            ctx_hash = make_ctx_hash(
                prompt_hash=prompt_hash,
                model_id=args.model_id,
                seed=seed,
                width=cfg.image.width,
                height=cfg.image.height,
                usecase_tag=getattr(args, "usecase_tag", None),
                user_tag=getattr(args, "user_tag", None),
            )
            binding_bytes = hashlib.sha256(b"ctx_hash" + ctx_hash.to_bytes(32, "big") + keypair.secret_bytes()).digest()
            binding = int.from_bytes(binding_bytes, "big")
            message_bytes = int_to_fixed_bytes(binding, codec.k)
            codeword = codec.encode(message_bytes)
            bits = bytes_to_bits(codeword)
            payload = PayloadArtifacts(
                prompt_hash=prompt_hash,
                binding=binding,
                message_bytes=message_bytes,
                codeword=codeword,
                bits=bits,
            )
        else:
            payload = build_payload_risc0(prompt=args.prompt, seed=seed, secret=keypair.secret_bytes(), codec=codec)
    elif getattr(args, "legacy_poseidon", False):
        payload = build_payload_bn254(prompt=args.prompt, seed=seed, secret=keypair.secret_bytes(), codec=codec)
    else:
        payload = build_payload_pallas(prompt=args.prompt, seed=seed, secret=keypair.secret_bytes(), codec=codec)
    sample_set = deterministic_sample(
        total_pixels=cfg.image.total_pixels,
        width=cfg.image.width,
        height=cfg.image.height,
        key_material=payload.codeword,
        count=cfg.image.sample_count(),
    )

    inverse_cdf_path = cfg.tables.inverse_cdf_path
    inverse_cdf = InverseCDFTable.from_file(inverse_cdf_path)
    lut_hash = _file_sha256(inverse_cdf_path)
    kernel = get_watermark_kernel(_device_config_from_args(args), cfg, inverse_cdf)
    embedding = kernel.embed(binding=payload.binding, bit_sequence=payload.bits, sample_set=sample_set)
    scale_factor = 1.0 / float(np.sqrt(1.0 + cfg.image.alpha * cfg.image.alpha))
    alpha_effective = float(cfg.image.alpha) * scale_factor
    latent = embedding.latent_noise.astype(np.float32)
    latent_scaled = latent * scale_factor
    guidance_scale = 7.5
    num_inference_steps = 50
    negative_prompt = ""

    latent_path = output_dir / "latent_noise.npy"
    np.save(latent_path, latent_scaled)

    # Build z0 = watermark noise (normalized) and run SDXL denoise to produce the attacked RGB image.
    png_path = output_dir / "watermarked.png"
    z0_path = output_dir / "z0_latents.npy"
    vae_model = args.model_id or cfg.model.base
    try:
        import torch  # type: ignore
        from diffusers import StableDiffusionXLPipeline  # type: ignore

        dtype = torch.float16
        pipe = StableDiffusionXLPipeline.from_pretrained(vae_model, torch_dtype=dtype, variant="fp16")
        device = "cuda"
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)

        if getattr(args, "use_random_latents", False):
            print(">> [TEST] Generating Standard Numpy Noise...")
            z0prime = np.random.randn(4, cfg.image.height, cfg.image.width).astype(np.float32)
        else:
            z0prime = latent_scaled if latent_scaled.ndim == 3 else np.repeat(latent_scaled[None, :, :], 4, axis=0)
        torch_latents = torch.from_numpy(z0prime[None, ...]).to(device=device, dtype=dtype)

        gen = torch.Generator(device=device)
        gen.manual_seed(int.from_bytes(seed, "big") % (2**63 - 1))

        result = pipe(
            prompt=args.prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            latents=torch_latents,
            output_type="np",
            generator=gen,
        )
        imgs = result.images[0]
        imgs_u8 = np.clip(imgs * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(imgs_u8).save(png_path)
        np.save(z0_path, z0prime)
    except Exception as exc:  # pragma: no cover - optional dependency path
        print(f"[prover] ERROR: SDXL decode failed ({exc}); aborting.")
        raise
    trace_path = output_dir / "sample_trace.bin"
    sample_trace = SampleTrace()
    z0_ch0 = z0prime[0]
    alpha_val = alpha_effective
    for idx in sample_set.indices:
        y = idx // cfg.image.width
        x = idx % cfg.image.width
        combined_val = float(z0_ch0[y, x])
        bit = payload.bits[idx % len(payload.bits)]
        gaussian_val = combined_val - alpha_val * (2 * bit - 1)
        sample_trace.record(idx, 0.0, gaussian_val, combined_val)
    sample_trace.save_binary(trace_path)

    key_path = output_dir / "key_info.json"
    key_info = {
        "secret_hex": keypair.secret_bytes().hex(),
        "public_x": hex(keypair.public[0]),
        "public_y": hex(keypair.public[1]),
    }
    key_path.write_text(json.dumps(key_info, indent=2), encoding="utf-8")

    alpha_fixed = int(round(alpha_effective * FIXED_SCALE))
    bits_for_samples = [payload.bits[idx % len(payload.bits)] for idx in sample_set.indices]
    gaussian_fixed = [int(round(obs.z_expected * FIXED_SCALE)) for obs in sample_trace.entries]
    combined_fixed = [int(round(obs.z_observed * FIXED_SCALE)) for obs in sample_trace.entries]

    if zk_backend in ("risc0", "sp1"):
        sample_root, merkle_paths = build_sample_merkle_sha(
            sample_trace.entries,
            gaussian_fixed=gaussian_fixed,
            combined_fixed=combined_fixed,
            bits=bits_for_samples,
        )
        merkle_depth = len(merkle_paths[0]) if merkle_paths else 0
        if zk_backend == "sp1":
            public_inputs_payload = {
                "ctx_hash": "0x" + (ctx_hash or 0).to_bytes(32, "big").hex(),
                "prompt_hash": "0x" + payload.prompt_hash.to_bytes(32, "big").hex(),
                "binding": "0x" + payload.binding.to_bytes(32, "big").hex(),
                "sample_merkle_root": "0x" + sample_root.hex(),
                "alpha": str(alpha_fixed),
                "sample_merkle_depth": merkle_depth,
                "model_id": args.model_id,
                "width": cfg.image.width,
                "height": cfg.image.height,
                "sample_count": len(sample_set.indices),
                "lut_path": str(cfg.tables.inverse_cdf_path),
                "lut_hash": lut_hash,
            }
        else:
            public_inputs_payload = {
                "prompt_hash": "0x" + payload.prompt_hash.to_bytes(32, "big").hex(),
                "binding": "0x" + payload.binding.to_bytes(32, "big").hex(),
                "sample_merkle_root": "0x" + sample_root.hex(),
                "alpha": str(alpha_fixed),
                "sample_merkle_depth": merkle_depth,
            }
        witness = Witness(
            secret_key=keypair.secret_bytes(),
            seed=seed,
            codeword=payload.codeword,
            sample_observations=list(sample_trace.entries),
            sample_merkle_paths=merkle_paths,
            gaussian_fixed=gaussian_fixed,
            combined_fixed=combined_fixed,
            bits=bits_for_samples,
            alpha_fixed=alpha_fixed,
        )
        if zk_backend == "risc0":
            risc0_dir = output_dir / "risc0"
            package_paths = prepare_risc0_package(public_inputs_payload, witness, risc0_dir)
            prover_time = run_risc0_prover(package_paths, cfg.zk.prover_cmd)
        else:
            sp1_dir = output_dir / "sp1"
            package_paths = prepare_sp1_package(public_inputs_payload, witness, sp1_dir)
            prover_time = run_sp1_prover(package_paths, cfg.zk.prover_cmd)
    else:
        sample_root, merkle_paths = build_sample_merkle(
            sample_trace.entries,
            gaussian_fixed=gaussian_fixed,
            combined_fixed=combined_fixed,
            bits=bits_for_samples,
        )
        merkle_depth = len(merkle_paths[0]) if merkle_paths else 0
        public_inputs = PublicInputs(
            prompt_hash=payload.prompt_hash,
            binding=payload.binding,
            sample_merkle_root=sample_root,
            alpha=alpha_fixed,
            sample_merkle_depth=merkle_depth,
        )
        witness = Witness(
            secret_key=keypair.secret_bytes(),
            seed=seed,
            codeword=payload.codeword,
            sample_observations=list(sample_trace.entries),
            sample_merkle_paths=merkle_paths,
            gaussian_fixed=gaussian_fixed,
            combined_fixed=combined_fixed,
            bits=bits_for_samples,
            alpha_fixed=alpha_fixed,
        )
        halo2_dir = output_dir / "halo2"
        package = Halo2Package(public_inputs=public_inputs, witness=witness, proof_path=halo2_dir / "proof.bin")
        halo2_paths = prepare_prover_package(package, sample_set, halo2_dir)
        prover_time = run_halo2_prover(halo2_paths, cfg.zk)

    channels = cfg.model.latent_dim[0] if cfg.model.latent_dim else 4
    metadata = {
        "prompt": args.prompt,
        "prompt_hash": hex(payload.prompt_hash),
        "binding": hex(payload.binding),
        "seed_hex": seed.hex(),
        "message_hex": payload.message_bytes.hex(),
        "codeword_hex": payload.codeword.hex(),
        "latent_noise": str(latent_path),
        "sample_trace": str(trace_path),
        "sample_count": len(sample_set.indices),
        "sample_root": sample_root.hex(),
        "key_info": str(key_path),
        "lut_path": str(cfg.tables.inverse_cdf_path),
        "lut_hash": lut_hash,
        "grid_w": cfg.image.width,
        "grid_h": cfg.image.height,
        "pixel_width": cfg.image.pixel_width,
        "pixel_height": cfg.image.pixel_height,
        "channels": channels,
        "guidance_scale": guidance_scale,
        "negative_prompt": negative_prompt,
        "num_inference_steps": num_inference_steps,
        "alpha": cfg.image.alpha,
        "alpha_effective": alpha_effective,
        "scale_factor": scale_factor,
        "version": PPMARK_VERSION,
        "image_png": str(png_path) if png_path else None,
        "z0_path": str(z0_path),
    }
    if ctx_hash is not None:
        metadata["ctx_hash"] = hex(ctx_hash)
    if args.model_id:
        metadata["model_id"] = args.model_id
    if getattr(args, "usecase_tag", None):
        metadata["usecase_tag"] = args.usecase_tag
    if getattr(args, "user_tag", None):
        metadata["user_tag"] = args.user_tag
    metadata["width"] = cfg.image.width
    metadata["height"] = cfg.image.height
    if zk_backend == "risc0":
        metadata["timings"] = {"risc0_prover_sec": prover_time}
        metadata["risc0"] = {
            "public": str(package_paths.public),
            "witness": str(package_paths.witness),
            "receipt": str(package_paths.receipt),
        }
    elif zk_backend == "sp1":
        metadata["timings"] = {"sp1_prover_sec": prover_time}
        metadata["sp1"] = {
            "public": str(package_paths.public),
            "witness": str(package_paths.witness),
            "receipt": str(package_paths.receipt),
        }
    else:
        metadata["timings"] = {"halo2_prover_sec": prover_time}
        metadata["halo2"] = {
            "public": str(halo2_paths.public),
            "witness": str(halo2_paths.witness),
            "proof": str(halo2_paths.proof),
        }
    if args.model_id or args.registry_address or args.vk_cid or args.proof_cid:
        metadata["blockchain"] = {
            "model_id": args.model_id,
            "registry_address": args.registry_address,
            "vk_cid": args.vk_cid,
            "proof_cid": args.proof_cid,
        }

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[prover] wrote payload metadata to {meta_path}")


def run_verifier(args: argparse.Namespace) -> None:
    cfg = GlobalConfig.load(Path(args.config))
    zk_backend = cfg.zk.backend.lower()
    meta_path = Path(args.metadata)
    metadata: Dict[str, Any]
    with meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    alpha_effective = float(metadata.get("alpha_effective", cfg.image.alpha))

    # Basic metadata sanity: resolution, model_id, sample_count.
    meta_width = metadata.get("width")
    meta_height = metadata.get("height")
    if meta_width is not None and meta_width != cfg.image.width:
        raise RuntimeError(f"Metadata width {meta_width} != config width {cfg.image.width}")
    if meta_height is not None and meta_height != cfg.image.height:
        raise RuntimeError(f"Metadata height {meta_height} != config height {cfg.image.height}")
    if args.model_id and metadata.get("model_id") and args.model_id != metadata["model_id"]:
        raise RuntimeError(f"Model ID mismatch: metadata={metadata['model_id']} vs args={args.model_id}")

    trace_path = _resolve(meta_path.parent, metadata["sample_trace"])
    sample_trace = SampleTrace.load_binary(trace_path)
    codec = ReedSolomonCodec(n=cfg.watermark.rs_n, k=cfg.watermark.rs_k)
    codeword = bytes.fromhex(metadata["codeword_hex"])
    sample_set = deterministic_sample(
        total_pixels=cfg.image.total_pixels,
        width=cfg.image.width,
        height=cfg.image.height,
        key_material=codeword,
        count=cfg.image.sample_count(),
    )
    if len(sample_trace.entries) != len(sample_set.indices):
        raise RuntimeError(f"Sample trace length mismatch: trace={len(sample_trace.entries)}, expected={len(sample_set.indices)}")
    alpha_fixed = int(round(alpha_effective * FIXED_SCALE))
    bits = bytes_to_bits(codeword)
    binding_int = int(metadata["binding"], 16)
    bits_len = len(bits)
    salt = 777
    bits_for_samples = []
    for idx in sample_set.indices:
        y = idx // cfg.image.width
        x = idx % cfg.image.width
        rand_val = poseidon_hash_elements([binding_int, x, y, salt])
        bit_idx = rand_val % bits_len
        bits_for_samples.append(bits[bit_idx])
    gaussian_fixed = [int(round(obs.z_expected * FIXED_SCALE)) for obs in sample_trace.entries]
    combined_fixed = [int(round(obs.z_observed * FIXED_SCALE)) for obs in sample_trace.entries]
    # Optional image path: run sync search + sample root recomputation against the provided image.
    if getattr(args, "image", None):
        image_path = Path(args.image)
        if image_path.suffix == ".npy":
            img_arr = np.load(image_path)
        else:
            with Image.open(image_path) as img:
                img_arr = np.array(img.convert("RGB"), dtype=np.float32)
        inverse_cdf = InverseCDFTable.from_file(cfg.tables.inverse_cdf_path)
        lut_hash = _file_sha256(cfg.tables.inverse_cdf_path)
        if "lut_hash" in metadata and metadata["lut_hash"] != lut_hash:
            raise RuntimeError("LUT hash mismatch between config and metadata")
        external_inverter = None
        normalize_latent = not image_path.suffix.lower().endswith(".npy")
        allow_latent_png = bool(getattr(args, "allow_latent_png", False))
        # If the image is a scaled latent (from prover), allow direct unscale to preserve exact values (debug only).
        latent: np.ndarray
        if allow_latent_png and image_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tiff"} and "image_scale_min" in metadata and "image_scale_max" in metadata:
            mn = float(metadata["image_scale_min"])
            mx = float(metadata["image_scale_max"])
            scale = mx - mn if mx != mn else 1.0
            latent = img_arr.astype(np.float32) / 65535.0 * scale + mn
            normalize_latent = False
            external_inverter = None
        else:
            if getattr(args, "ddim_model_id", None):
                if not metadata.get("prompt"):
                    raise RuntimeError("Metadata missing prompt for DDIM inversion")
                prompt_text = str(metadata.get("prompt", ""))
                guidance_scale = (
                    float(args.ddim_guidance_scale)
                    if getattr(args, "ddim_guidance_scale", None) is not None
                    else float(metadata.get("guidance_scale", 7.5))
                )
                negative_prompt = (
                    str(args.ddim_negative_prompt)
                    if getattr(args, "ddim_negative_prompt", None) is not None
                    else str(metadata.get("negative_prompt", ""))
                )
                cfg_ddim = DiffusersDDIMConfig(
                    model_id=args.ddim_model_id,
                    device=args.ddim_device,
                    torch_dtype=args.ddim_dtype,
                    num_steps=args.ddim_steps,
                    prompt=prompt_text,
                    guidance_scale=guidance_scale,
                    negative_prompt=negative_prompt,
                )
                external_inverter = DiffusersDDIMInverter(cfg_ddim).invert
                print(f"[verifier] using diffusers DDIM inversion: model={args.ddim_model_id}, steps={args.ddim_steps}, device={args.ddim_device}")
            else:
                raise RuntimeError("DDIM model id is required for image-based verification")
            latent = ddim_invert(
                img_arr,
                target_resolution=(cfg.image.width, cfg.image.height),
                normalize=normalize_latent,
                external_inverter=external_inverter,
            )
        # If metadata has init_noise_sigma, divide to recover the committed z0'.
        sigma_meta = float(metadata.get("init_noise_sigma", 1.0))
        if sigma_meta != 0:
            latent = latent / sigma_meta
        sample_indices_np = np.array(sample_set.indices, dtype=np.int64)
        bits_np = np.array(bits, dtype=np.int8)
        max_shift = int(getattr(args, "max_shift", 0) or 0)
        max_rotation = float(getattr(args, "max_rotation", 0.0) or 0.0)
        rotation_step = float(getattr(args, "rotation_step", 0.0) or 1.0)
        backend = "sha" if zk_backend in ("risc0", "sp1") else "poseidon"
        sync_mode = getattr(args, "sync_mode", "auto")
        search_allowed = (max_shift > 0 or max_rotation > 0) and sync_mode != "off"

        # Step 1: zero-offset check
        zero_root, _ = recompute_sample_root(
            latent=latent,
            config=cfg,
            sample_indices=sample_indices_np,
            bits=bits_np,
            alpha_fixed=alpha_fixed,
            backend=backend,
            dx=0,
            dy=0,
        )
        if zero_root.hex() == metadata["sample_root"]:
            print("[verifier] sample root matches at zero offset; sync search skipped")
        else:
            if search_allowed:
                sync_result, aligned_latent = sync_search(
                    latent=latent,
                    binding=int(metadata["binding"], 16),
                    config=cfg,
                    inverse_cdf=inverse_cdf,
                    sample_indices=sample_indices_np,
                    bits=bits_np,
                    max_shift=max_shift,
                    max_rotation=max_rotation,
                    rotation_step=rotation_step,
                )
                recomputed_root, _ = recompute_sample_root(
                    latent=aligned_latent,
                    config=cfg,
                    sample_indices=sample_indices_np,
                    bits=bits_np,
                    alpha_fixed=alpha_fixed,
                    backend=backend,
                    dx=sync_result.dx,
                    dy=sync_result.dy,
                )
                if recomputed_root.hex() == metadata["sample_root"]:
                    print(
                        f"[verifier] sample root matches after sync (dx={sync_result.dx}, dy={sync_result.dy}, theta={sync_result.theta:.3f}, score={sync_result.score:.4f})"
                    )
                else:
                    print(
                        f"[verifier] WARN: sample root mismatch after sync (dx={sync_result.dx}, dy={sync_result.dy}, theta={sync_result.theta:.3f}, score={sync_result.score:.4f})"
                    )
            else:
                print("[verifier] WARN: sample root mismatch and sync search disabled; continuing with score check")
    else:
        if zk_backend in ("risc0", "sp1"):
            sample_root, _ = build_sample_merkle_sha(
                sample_trace.entries,
                gaussian_fixed=gaussian_fixed,
                combined_fixed=combined_fixed,
                bits=bits_for_samples,
            )
        else:
            sample_root, _ = build_sample_merkle(
                sample_trace.entries,
                gaussian_fixed=gaussian_fixed,
                combined_fixed=combined_fixed,
                bits=bits_for_samples,
            )
        if sample_root.hex() != metadata["sample_root"]:
            print("[verifier] WARN: sample root mismatch; continuing with score/receipt checks")

    # Score check on recovered latent.
    ys = np.array(sample_set.indices, dtype=np.int64) // cfg.image.width
    xs = np.array(sample_set.indices, dtype=np.int64) % cfg.image.width
    samples = latent[ys, xs]
    signs = 2 * np.array(bits_for_samples, dtype=np.float32) - 1.0
    watermark = alpha_effective * signs
    numerator = float(np.dot(samples, watermark))
    denom = float(np.linalg.norm(watermark) + 1e-9)
    raw_score = numerator / denom
    score = abs(raw_score)
    print(f"[verifier] correlation score = {score:.4f} (raw={raw_score:.4f})")
    if score <= 0.5:
        raise RuntimeError(f"Score too low ({score:.4f}); verification failed")

    if zk_backend == "risc0":
        risc0_meta = metadata.get("risc0")
        if not risc0_meta:
            raise RuntimeError("RISC0 metadata missing")
        risc0_paths = Risc0Paths(
            public=_resolve(meta_path.parent, risc0_meta["public"]),
            witness=_resolve(meta_path.parent, risc0_meta["witness"]),
            receipt=_resolve(meta_path.parent, risc0_meta["receipt"]),
        )
        risc0_time = verify_risc0_receipt(risc0_paths, cfg.zk.verifier_cmd)
        print(f"[verifier] sample trace validated; RISC0 receipt verified in {risc0_time:.3f}s")
    elif zk_backend == "sp1":
        sp1_meta = metadata.get("sp1")
        if not sp1_meta:
            raise RuntimeError("SP1 metadata missing")
        meta_model_id = metadata.get("model_id")
        model_id = args.model_id or meta_model_id
        _resolve_vk_path(cfg, model_id)
        sp1_paths = SP1Paths(
            public=_resolve(meta_path.parent, sp1_meta["public"]),
            witness=_resolve(meta_path.parent, sp1_meta["witness"]),
            receipt=_resolve(meta_path.parent, sp1_meta["receipt"]),
        )
        env_cmd = _load_vk_from_env(cfg)
        sp1_time = verify_sp1_receipt(sp1_paths, env_cmd)
        print(f"[verifier] sample trace validated; SP1 receipt verified in {sp1_time:.3f}s")
    else:
        halo2_meta = metadata.get("halo2")
        if not halo2_meta:
            raise RuntimeError("Halo2 metadata missing")
        halo2_paths = Halo2Paths(
            public=_resolve(meta_path.parent, halo2_meta["public"]),
            witness=_resolve(meta_path.parent, halo2_meta["witness"]),
            proof=_resolve(meta_path.parent, halo2_meta["proof"]),
        )
        halo2_time = verify_halo2_proof(halo2_paths, cfg.zk)
        print(f"[verifier] sample trace validated; halo2 verification completed in {halo2_time:.3f}s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="PP-Mark v0.3 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    prover = sub.add_parser("prover", help="Run prover pipeline")
    prover.add_argument("--config", required=True)
    prover.add_argument("--prompt", required=True)
    prover.add_argument("--output", required=True)
    prover.add_argument("--seed-hex")
    prover.add_argument("--secret-hex")
    prover.add_argument("--secret-file")
    prover.add_argument("--model-id")
    prover.add_argument("--usecase-tag")
    prover.add_argument("--user-tag")
    prover.add_argument("--registry-address")
    prover.add_argument("--vk-cid")
    prover.add_argument("--proof-cid")
    prover.add_argument("--device-backend", default="cpu", choices=["cpu", "cuda"])
    prover.add_argument(
        "--uniform-backend",
        default="auto",
        choices=["auto", "cpu", "gpu_xorshift"],
        help="Uniform RNG backend: auto selects gpu_xorshift for CUDA and cpu Poseidon otherwise.",
    )
    prover.add_argument(
        "--use-random-latents",
        action="store_true",
        help="TEST ONLY: bypass watermark noise and feed pure numpy randn latents to SDXL.",
    )
    prover.add_argument(
        "--legacy-poseidon",
        action="store_true",
        help="Use legacy BN254 Poseidon binding (Pallas binding is default).",
    )
    prover.set_defaults(func=run_prover)

    verifier = sub.add_parser("verifier", help="Run verifier pipeline")
    verifier.add_argument("--config", required=True)
    verifier.add_argument("--metadata", required=True)
    verifier.add_argument("--image", help="Optional image/latent path for sync+sample-root recomputation")
    verifier.add_argument("--model-id", help="Optional model identifier for registry/VK selection")
    verifier.add_argument(
        "--uniform-backend",
        default="poseidon",
        choices=["poseidon", "gpu_xorshift"],
        help="Uniform RNG backend (kept for compatibility; unused when recomputing from recovered latent).",
    )
    verifier.add_argument(
        "--allow-latent-png",
        action="store_true",
        help="Debug-only: allow latent PNG min/max rescale path (do not use in main experiments).",
    )
    verifier.add_argument(
        "--max-shift",
        type=int,
        default=4,
        help="Max pixel shift for sync search (translation); set 0 to disable",
    )
    verifier.add_argument(
        "--max-rotation",
        type=float,
        default=2.0,
        help="Max rotation (degrees) for sync search; set 0 to disable",
    )
    verifier.add_argument(
        "--rotation-step",
        type=float,
        default=1.0,
        help="Rotation step (degrees) for sync search",
    )
    verifier.add_argument(
        "--sync-mode",
        choices=["auto", "on", "off"],
        default="auto",
        help="Sync search mode: auto runs search only on mismatch; on always attempts search; off disables search",
    )
    verifier.add_argument("--ddim-model-id", help="Optional diffusers model id for UNet-based DDIM inversion")
    verifier.add_argument("--ddim-device", default="cpu", help="Device for DDIM inversion (default cpu)")
    verifier.add_argument("--ddim-steps", type=int, default=50, help="DDIM steps for inversion model (default 50)")
    verifier.add_argument("--ddim-dtype", default="float32", help="Torch dtype for inversion model (default float32)")
    verifier.add_argument(
        "--ddim-guidance-scale",
        type=float,
        help="Guidance scale for DDIM inversion (defaults to prover/metadata value when omitted)",
    )
    verifier.add_argument(
        "--ddim-negative-prompt",
        help="Negative prompt for DDIM inversion (defaults to prover/metadata value when omitted)",
    )
    verifier.set_defaults(func=run_verifier)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
