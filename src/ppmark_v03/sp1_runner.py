"""SP1 prover/verifier scaffolding (stub host)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from .halo2_interface import Witness


@dataclass(slots=True)
class SP1Paths:
    public: Path
    witness: Path
    receipt: Path


def _run_command(cmd: str, env: Dict[str, str]) -> None:
    args = shlex.split(cmd)
    subprocess.run(args, check=True, env=env)


def prepare_sp1_package(public_inputs: Dict[str, str | int], witness: Witness, output_dir: Path) -> SP1Paths:
    output_dir.mkdir(parents=True, exist_ok=True)
    witness.require_fixed()
    public_path = output_dir / "public_inputs.json"
    witness_path = output_dir / "witness.json"
    receipt_path = output_dir / "receipt.bin"

    with public_path.open("w", encoding="utf-8") as handle:
        json.dump(public_inputs, handle, indent=2)

    payload = witness.to_json()
    with witness_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return SP1Paths(public=public_path, witness=witness_path, receipt=receipt_path)


def run_sp1_prover(paths: SP1Paths, prover_cmd: str | None) -> float:
    start = time.time()
    cmd = prover_cmd or "./sp1/target/release/sp1-genguard-host"
    full = f"{cmd} prove --public {paths.public} --witness {paths.witness} --receipt {paths.receipt}"
    _run_command(full, os.environ.copy())
    elapsed = time.time() - start
    print(f"[sp1] prover elapsed: {elapsed:.3f}s")
    return elapsed


def verify_sp1_receipt(paths: SP1Paths, verifier_cmd: str | None) -> float:
    start = time.time()
    cmd = verifier_cmd or "./sp1/target/release/sp1-genguard-host"
    full = f"{cmd} verify --receipt {paths.receipt}"
    _run_command(full, os.environ.copy())
    elapsed = time.time() - start
    print(f"[sp1] receipt verified in {elapsed:.3f}s")
    return elapsed
