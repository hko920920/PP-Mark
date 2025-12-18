# SP1 Turbo (v4.0.0) Scaffold

This workspace prepares a GPU-ready SP1 Turbo setup for the PP-Mark watermark prover.
It pins the CUDA-enabled `sp1-sdk = 4.0.0` and applies SHA-256 precompile patches so
SHA-heavy workloads offload to the SP1 syscall path (succinct labs fork).

## Prereqs (H100, Ubuntu 24.04)
- CUDA 12.2 toolchain (driver 535.x)
- GCC 12: `sudo apt install gcc-12 g++-12`
- SP1 toolchain: `curl -L https://sp1up.succinct.xyz | bash` then `sp1up --version v4.0.0`
- Rust toolchain: use the SP1-provided nightly from `sp1up` (stable `rustc` fails on `p3-baby-bear` AVX512 feature).

## Build
```bash
# from repo root
./scripts/build_sp1_h100.sh cuda   # or cpu
```
Artifacts land in `target-sp1/release/sp1-genguard-host`.

## Status
- Host binary is a stub: CLI shape matches RISC0 (`prove|verify --public --witness --receipt`),
  writes a placeholder receipt, and validates JSON shape. SP1 session wiring is TODO.
- Next steps: add SP1 guest with SHA precompile path, wire host to SP1 prover API, and plug the
  Python CLI (`backend="sp1"`) into the real host binary.

## Known build note
- Building with stable Rust 1.91 fails on `p3-baby-bear` (`#![feature(stdarch_x86_avx512)]`). Use
  the SP1-provided nightly toolchain (`sp1up --version v4.0.0`) before running `cargo build`.
