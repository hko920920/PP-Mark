# PP-Mark v0.3 — ZK-GenGuard V2 Reference

This repository contains the v0.3 implementation of PP-Mark (a.k.a. ZK-GenGuard V2).  The code focuses on the new Poseidon/RS binding, deterministic sampling, Halo2 interface, the CPU-to-CUDA watermark embedding pipeline, **and a RISC Zero zkVM prover path tuned for H100**.  Legacy v0.2 artifacts are kept only for backward-compatibility (`src/ppmark_v02/`).

## Features
- Deterministic 1% sampling (`src/ppmark_v03/sampling.py`) and spread-spectrum embedding (`src/ppmark_v03/embedding.py`).
- Poseidon payload binding (Pallas default, legacy BN254 optional) + BN254 EdDSA keys (`src/ppmark_v03/crypto.py`, `src/ppmark_v03/keys.py`).
- Halo2 prover/verifier packaging with stub runner (`halo2_runner.py`, `scripts/halo2_stub.py`).
- CLI for prover/verifier (`python -m ppmark_v03.cli ...`).
- Attack suite scaffold (`scripts/run_attack_suite.py`) enumerating Müller/Zhao/geometry/quality/ZKP tests.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run the prover (CPU path):
```bash
python -m ppmark_v03.cli prover \
    --config config.json \
    --prompt "PP-Mark v0.3 demo" \
    --output out_demo \
    [--device-backend cuda --uniform-backend gpu_xorshift]
```

Run the verifier:
```bash
python -m ppmark_v03.cli verifier \
    --config config.json \
    --metadata out_demo/metadata.json
```
Timings: metadata includes `timings.halo2_prover_sec`; verifier prints elapsed time.

Attack suite placeholder:
```bash
python scripts/run_attack_suite.py \
    --config config.json \
    --metadata out_demo/metadata.json \
    --output attack_logs
```
Results are marked `skipped` until GPU/CUDA/Halo2 tooling is connected.

## RISC Zero & Halo2 Notes
- Default `zk.backend` is now `risc0`; the prover/verifier calls `./risc0/host/target/release/zk-genguard-host prove|verify` and produces a `receipt.bin`.  Build with `cargo build --release -p zk-genguard-host` under `risc0/` (add `--features cuda` on H100; tune `RISC0_SEGMENT_LIMIT_PO2`).
- H100/Ubuntu 24.04 GPU stack and build steps are documented in `docs/risc0_v3_h100_plan.md` (shortcut builder: `./scripts/build_risc0_h100.sh [cpu|cuda]`).
- Halo2 support remains available by setting `zk.backend="halo2-kzg"` in `config*.json`.  Halo2 binaries stay at `halo2_prover/target/release/new_prover` and `new_verifier`; the current circuit is a placeholder (no constraints enforced yet).  Config defaults have been updated (`k=20` for full config, `k=17` for `config_small.json`).
- The CLI expects `config.json` to point to `tables/invcdf_gaussian.bin` and Halo2 commands.  By default it uses `scripts/halo2_stub.py`.  The Rust demo circuit in `halo2_prover/` can be invoked by pointing `zk.prover_cmd`/`zk.verifier_cmd` to a built binary that understands `HALO2_MODE=prove|verify` and `HALO2_PUBLIC`/`HALO2_WITNESS`/`HALO2_PROOF`/`HALO2_K`.
- To enable CUDA, install `cupy` on a GPU server (`libnvrtc.so.12` + CUDA headers required) and invoke the prover with `DeviceConfig(backend="cuda")` inside the CLI or modify the config accordingly. Conda installs auto-export `CUDA_PATH` when absent.
- Attack suite `zkp_performance` entry now reads proof size and prover timing from metadata when available.
- Uniform RNG options: `--uniform-backend auto` (default) uses GPU xorshift when CUDA is selected and Poseidon-on-CPU otherwise; set `--uniform-backend cpu` for Poseidon parity or `gpu_xorshift` to force GPU RNG explicitly.
- Halo2 binaries now live at `halo2_prover/target/release/new_prover` and `new_verifier`; the current circuit is a placeholder (no constraints enforced yet). Config defaults have been updated (`k=20` for full config, `k=17` for `config_small.json`).

## Repo Layout
```
README.md                    # current file
pyproject.toml               # Python package metadata
scripts/                     # CLI helpers, halo2 stub, attack suite
src/ppmark_v03/              # v0.3 implementation
src/ppmark_v02/              # legacy v0.2 LiteVAE stack (reference only)
docs/architecture.md         # v0.3 architecture notes
halo2_prover/                # placeholder halo2 Rust workspace (copied)
out_demo*/, out_stub/        # sample outputs (included intentionally)
attack_logs/                 # attack suite reports
```

## Next Steps
- Implement CUDA kernels and replace the CuPy placeholder.
- Connect the real Halo2 prover/verifier and measure performance.
- Add Blind Sync + DDIM inversion for full extraction.
- Wire IPFS/Solidity hooks using `docs/ipfs_solidity_plan.md` as reference.
