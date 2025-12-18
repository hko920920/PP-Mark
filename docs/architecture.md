# PP-Mark v0.3 Architecture Notes

This document summarizes the current pp_mark_v0.3 codebase (the files under `src/ppmark_v03/`).  It replaces the legacy v0.2/v2.0 description and matches the "ZK-GenGuard V2" spec.

## Module Breakdown

| Path | Purpose |
| ---- | ------- |
| `config.py` | Defines strongly-typed dataclasses (`ImageConfig`, `ZKConfig`, etc.) and JSON load/dump helpers. |
| `crypto.py` | Poseidon-friendly hashing helpers, prompt hashing, payload binding, and deterministic sampling seeds. |
| `keys.py` | BN254 EdDSA keypair generation via `py-ecc`. |
| `payload.py` | Builds the payload binding, RS(64,32) codeword, and bitstream. |
| `rs.py` | Thin wrapper over `reedsolo` with validation helpers. |
| `sampling.py` | Deterministic 1% coordinate selection + binary trace logger for sampled observations. |
| `tables.py` | Inverse CDF lookup loader; consumes `tables/invcdf_gaussian.bin`. |
| `noise.py` | CPU reference for spread-spectrum noise synthesis (Poseidon uniforms + LUT lookup). |
| `embedding.py` | End-to-end watermark injection over the latent grid + sample trace extraction. |
| `cuda.py` | Kernel interface abstraction; currently provides CPU implementation and a CuPy-based placeholder. |
| `halo2_interface.py` | Public/witness structs shared between Python and Halo2. |
| `halo2_runner.py` | Serializes inputs and invokes an external Halo2 prover/verifier (stubbed by default). |
| `risc0_runner.py` | Serializes the same witness/public inputs and invokes the RISC Zero host binary, producing a receipt. |
| `cli.py` | Typer-free CLI entrypoint (`python -m ppmark_v03 ...`) for prover/verifier flows. |

## Prover Flow (`ppmark_v03.cli`)

1. Load `config.json` via `GlobalConfig` and parse CLI arguments (prompt, seed, optional model/registry metadata).
2. Generate/resolve EdDSA keys.
3. Build payload (prompt hash → Poseidon binding → RS codeword → bitstream).
4. Deterministically select sample coordinates using the RS codeword as key material.
5. Load the inverse CDF table and obtain a `WatermarkKernel` (CPU by default, CUDA in GPU setups).
6. Embed watermark noise and collect sample trace (`SampleTrace`).
7. Serialize Halo2 public inputs + witness (`halo2_interface`), store artifacts under `out_*`.
8. Call the configured proof backend:  
   - **RISC0 (default):** `risc0_runner.py` writes the same JSON pair and calls `./risc0/host/target/release/zk-genguard-host prove ...`, which generates and verifies a receipt. Binding + sample Merkle root are recomputed with SHA-256 inside the guest.  
   - **Halo2 (optional):** `halo2_runner.py` (or `scripts/halo2_stub.py`) invokes `new_prover`/`new_verifier` binaries via env vars `HALO2_PUBLIC`/`HALO2_WITNESS`/`HALO2_PROOF`.
9. Emit `metadata.json` containing prompt/payload hashes, halo2 file paths, and optional blockchain/IPFS placeholders.

## Verifier Flow

1. Load metadata + `config.json`.
2. Recompute deterministic sample set from the stored codeword and compare with the recorded trace (length + Merkle root).
3. Load the Halo2 proof paths from metadata and call the verifier command (stub or actual Rust binary).
4. Print status; future work will plug in Blind Sync + DDIM inversion before feeding the recovered payload bits into Halo2.

**Circuit status (new):** The Rust `WMCircuit` now enforces Poseidon(binding=Poseidon(prompt_hash, seed, secret)), bit booleanity, `combined = gaussian + alpha*(2*bit-1)`, and Poseidon Merkle root over sampled observations (paths supplied by Python). The RISC0 guest enforces the combined relation + Merkle root with SHA-256 and binding hash = SHA-256(prompt_hash||seed||secret) pending Poseidon precompile integration.

## GPU & Halo2 Notes

- `cuda.py` now runs a fused CuPy RawKernel for inverse-CDF lookup + spread-spectrum addition and defaults to GPU xorshift uniforms when `backend="cuda"` (set `uniform_backend="cpu"` for Poseidon-parity tests). NVRTC + CUDA headers are required; conda-based setups auto-export `CUDA_PATH` to the environment if absent.
- Halo2 integration is mediated by JSON inputs + environment variables (`HALO2_PUBLIC`, `HALO2_WITNESS`, `HALO2_PROOF`).  `scripts/halo2_stub.py` exists purely to exercise the workflow until the real Rust prover lands. The `halo2_prover` workspace now exposes `new_prover`/`new_verifier` binaries wired into `config*.json`; the circuit now enforces Poseidon(binding = Poseidon(prompt_hash, seed, secret)), boolean bits, combined = gaussian + alpha*(2*bit - 1), and Poseidon Merkle root checks over sampled observations (paths supplied from Python).

## Attack/Test Harness

`scripts/run_attack_suite.py` enumerates the required evaluations (Müller forge/erasure/re-prompt, Zhao re-generation, geometry suite, image quality, ZKP performance).  Each entry is currently marked "skipped" until the GPU pipeline and external tools are available.
