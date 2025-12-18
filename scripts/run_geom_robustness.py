"""
Basic geometric/compression robustness harness.

Given a metadata file and the corresponding watermarked image, apply a set of
transformations (rotation, translation via shift, resize, JPEG re-encode) and
run the verifier with sync search enabled. This is a quick sanity harness; not
meant for large-scale benchmarking.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageChops


def _run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def rotate_image(image: Image.Image, degrees: float) -> Image.Image:
    return image.rotate(degrees, resample=Image.BICUBIC, expand=False)


def shift_image(image: Image.Image, dx: int, dy: int) -> Image.Image:
    return ImageChops.offset(image, dx, dy)


def resize_image(image: Image.Image, scale: float) -> Image.Image:
    w, h = image.size
    target = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(target, resample=Image.BICUBIC)


def jpeg_reencode(image: Image.Image, quality: int) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        image.save(path, format="JPEG", quality=quality, subsampling=2)
        with Image.open(path) as img:
            return img.convert("RGB")
    finally:
        path.unlink(missing_ok=True)


def run_verifier(
    config: Path,
    metadata: Path,
    image_path: Path,
    max_shift: int,
    max_rotation: float,
    rotation_step: float,
) -> None:
    cmd = [
        "python",
        "-m",
        "ppmark_v03.cli",
        "verifier",
        "--config",
        str(config),
        "--metadata",
        str(metadata),
        "--image",
        str(image_path),
        "--max-shift",
        str(max_shift),
        "--max-rotation",
        str(max_rotation),
        "--rotation-step",
        str(rotation_step),
    ]
    _run(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Geometric/compression robustness harness")
    parser.add_argument("--config", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--image", required=True, help="Original watermarked image path")
    parser.add_argument("--max-shift", type=int, default=4)
    parser.add_argument("--max-rotation", type=float, default=2.0)
    parser.add_argument("--rotation-step", type=float, default=1.0)
    args = parser.parse_args()

    base_img = Image.open(args.image).convert("RGB")
    tests: List[Tuple[str, Image.Image]] = []

    # Rotations
    for deg in [-2, -1, 0, 1, 2]:
        tests.append((f"rot_{deg}", rotate_image(base_img, deg)))

    # Shifts
    for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (0, 0)]:
        tests.append((f"shift_{dx}_{dy}", shift_image(base_img, dx, dy)))

    # Resizes
    for scale in [0.98, 1.0, 1.02]:
        tests.append((f"scale_{scale}", resize_image(base_img, scale)))

    # JPEG qualities
    for q in [95, 85, 75]:
        tests.append((f"jpeg_{q}", jpeg_reencode(base_img, q)))

    tmp_dir = Path(tempfile.mkdtemp(prefix="geom_robust_"))
    print(f"[harness] running {len(tests)} transformed cases; temp dir={tmp_dir}")

    for name, img in tests:
        out_path = tmp_dir / f"{name}.png"
        img.save(out_path)
        try:
            run_verifier(
                config=Path(args.config),
                metadata=Path(args.metadata),
                image_path=out_path,
                max_shift=args.max_shift,
                max_rotation=args.max_rotation,
                rotation_step=args.rotation_step,
            )
            print(f"[ok] {name}")
        except subprocess.CalledProcessError as exc:
            print(f"[fail] {name}: verifier exited with {exc.returncode}")


if __name__ == "__main__":
    main()
