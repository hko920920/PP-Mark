"""
Zhao-style regeneration attack harness (reprompt/regen).

Provide an external generator command template to regenerate images with modified prompts.
The regenerated images are verified with sync search to measure watermark survival.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import List


def _run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zhao regen attack harness")
    parser.add_argument("--config", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--image", required=True, help="Original watermarked image path (unused by generator, for context)")
    parser.add_argument("--regen-cmd-template", required=True, help="Command template with {prompt} {output}")
    parser.add_argument("--prompts-file", required=True, help="File with one reprompt per line")
    parser.add_argument("--max-shift", type=int, default=4)
    parser.add_argument("--max-rotation", type=float, default=2.0)
    parser.add_argument("--rotation-step", type=float, default=1.0)
    args = parser.parse_args()

    base_dir = Path(tempfile.mkdtemp(prefix="zhao_regen_"))
    print(f"[harness] regen outputs under {base_dir}")

    prompts = [p.strip() for p in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if p.strip()]
    if not prompts:
        raise RuntimeError("No prompts provided")

    for idx, prompt in enumerate(prompts):
        out_path = base_dir / f"regen_{idx}.png"
        cmd_str = args.regen_cmd_template.format(prompt=prompt, output=out_path)
        print(f"[regen] prompt={prompt} -> {out_path}")
        _run(cmd_str.split())
        try:
            verify_cmd = [
                "python",
                "-m",
                "ppmark_v03.cli",
                "verifier",
                "--config",
                args.config,
                "--metadata",
                args.metadata,
                "--image",
                str(out_path),
                "--max-shift",
                str(args.max_shift),
                "--max-rotation",
                str(args.max_rotation),
                "--rotation-step",
                str(args.rotation_step),
            ]
            _run(verify_cmd)
            print(f"[ok] regen verified: {out_path}")
        except subprocess.CalledProcessError as exc:
            print(f"[fail] regen verify failed (code={exc.returncode}): {out_path}")


if __name__ == "__main__":
    main()
