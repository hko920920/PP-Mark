# Work Log

## 2025-02-15
- Implemented sync/extraction utilities with coarse alignment, deterministic DDIM inversion placeholder, and spread-spectrum demodulation plus RS decode diagnostics (`src/ppmark_v03/sync.py`).
- Added bit packing helper `bits_to_bytes` and exported it for recovery paths (`src/ppmark_v03/payload.py`, `src/ppmark_v03/__init__.py`).
- Added round-trip extraction tests covering clean and noisy/resized latents (`tests/test_sync.py`).
- Updated implementation plan to note extraction scaffold completion (`pp_mark_v0.3_implementation_plan.md`).

## 2025-02-16
- Added minimal DDIM encode path with pluggable epsilon predictor and deterministic schedule (`ddim_encode`, `DDIMSchedule`, `make_ddim_schedule`) while keeping backward-compatible normalization in `ddim_invert` (`src/ppmark_v03/sync.py`).
- Extended extraction entrypoint to pass DDIM options and added unit tests for the encode path (`tests/test_ddim_encode.py`).

## 2025-02-17
- Switched default configs to SP1 backend.
- Added SP1 ctx_hash/binding flow (`ctx_hash(prompt_hash, model_id, seed, w, h, usecase_tag, user_tag)`; binding = SHA256("ctx_hash"||ctx_hash||secret)); public inputs/metadata now carry ctx_hash/model_id/resolution/sample_count/lut_path/lut_hash.
- Updated SP1 guest/host to verify ctx_hash-based binding and accept expanded public inputs; `cargo check -p sp1-genguard-host` passes.
- Added sync search (translation+optional rotation) and sample-root recomputation in verifier; CLI flags `--image`, `--max-shift`, `--max-rotation`, `--rotation-step`.
- Added LUT hash check during verification.
- Added a geometric/compression robustness harness (`scripts/run_geom_robustness.py`) to run transformed images through the verifier with sync search.
- Added optional diffusers-based DDIM inversion hook (`ddim_unet.py` + verifier flags `--ddim-*`) and Zhao regen harness (`scripts/run_zhao_attack.py`).
- SP1 host now supports VK/PK override via `SP1_VK_PATH`/`SP1_PK_PATH`.
- Added VK registry support (`vk_path`/`vk_registry` in config) and model_id-based VK selection; sync search now gated (zero-offset check first, search on mismatch, or forced via `--sync-mode`).
- Pending experiment plan: pick a diffusers UNet/DDIM model id (e.g., `stabilityai/stable-diffusion-xl-base-1.0`), watermark an image via `cli prover` + diffusers decode, then run geometry/JPEG/Zhao harness with sync-mode auto; log pass/total, timings, and failure stages (DDIM/align/RS/proof). CPU/GPU choice and DDIM steps to be set based on provided model/device.

## 2025-02-18
- Locked experiment baseline to SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0`) with DDIM 50 steps on CUDA (`float16`), starting with 1024×1024 pixel inputs (latent 128×128×4) before extending to 1080×1080 pixels (latent 135×135×4).
- Clarified lattice: sampling/Merkle/proof use the latent 2D grid (H×W) as the index space; watermark noise is generated on H×W and broadcast uniformly across 4 channels. Extraction will compute per-channel soft bits and average them (channel-mean) to recover the payload.
- Proof/metadata fields to include to reduce config coupling: `grid_w`, `grid_h`, `channels=4`, `sample_count`, `alpha`, `lut_id/hash`, `ctx_hash`, `model_id`, `version` (plus existing LUT path/hash).
- Updated default config (`config.json`) to match the baseline: pixel_resolution 1024×1024, latent resolution 128×128, fixed `sample_count=1000` (override sample_rate), alpha 2.0; SP1 host command set to `./target/sp1/release/sp1-genguard-host`; added optional pixel resolution and sample_count override to config loader for clarity.
- Existing GPU proofs (reference): SP1 full 1080px run (`artifacts/outputs/out_sp1_1080_s1000_gpu_core_full/`, sp1_prover_sec≈91.4s, sample_count≈1000) and RISC0 full 1080px run (`artifacts/outputs/out_full_gpu_sample1000/`, risc0_prover_sec≈865s).
- SDXL/DDIM E2E pending: attempted to run SDXL base 1.0 + DDIM 50 (CUDA fp16) with 1024px→128×128 latent but blocked because Python toolchains (torch/cupy) currently report `cudaErrorNoDevice`.
- Env setup blockers: conda env creation fails (NoWritableEnvsDir + DNS lookup failure for `repo.anaconda.com`; libmamba plugin errors). `getent hosts repo.anaconda.com` fails (DNS). pip/conda package installs unreachable. Need either network access or pre-provisioned pytorch-cuda12.x + diffusers wheels and a writable env dir to proceed.
