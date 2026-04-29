# test_serial_vs_cuda_cmdline.py
import subprocess
import numpy as np
import os
from pathlib import Path


def read_pgm(path):
    """
    Minimal P5 PGM reader returning (img, W, H) where img is float32 (H,W).
    Assumes no comments after the header, matching your writer.
    """
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P5":
            raise ValueError(f"{path}: not a P5 PGM")

        # Skip comments
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()

        # At this point 'line' should contain width/height
        parts = line.split()
        if len(parts) == 2:
            width, height = map(int, parts)
            maxval = int(f.readline())
        else:
            # width and height split across lines
            width = int(parts[0])
            height = int(f.readline())
            maxval = int(f.readline())

        # Now read pixels
        data = np.frombuffer(f.read(width * height), dtype=np.uint8)
        img = data.astype(np.float32).reshape((height, width))
        return img, width, height


def compare_images(file1, file2, tol=1e-4):
    img1, w1, h1 = read_pgm(file1)
    img2, w2, h2 = read_pgm(file2)

    if (w1, h1) != (w2, h2):
        raise AssertionError(
            f"Size mismatch: {file1} is {w1}x{h1}, {file2} is {w2}x{h2}"
        )

    diff = np.abs(img1 - img2)
    max_diff = float(diff.max())
    mismatches = int(np.sum(diff > tol))

    print(f"    Max abs diff: {max_diff}")
    print(f"    Pixels diff > {tol}: {mismatches}")

    if mismatches != 0:
        raise AssertionError("    -> FAIL (outputs differ beyond tolerance)")
    else:
        print("    -> PASS")


def run_size_test(serial_exe, cuda_exe, W, H, tol=1e-4, out_dir="output"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    prefix = Path(out_dir) / f"test_{W}x{H}"
    serial_out = f"{prefix}_serial_out.pgm"
    cuda_out   = f"{prefix}_cuda_out.pgm"

    print(f"=== Testing size {W}x{H} ===")

    # Run serial in synthetic mode
    print("  Running serial (synthetic mode) ...")
    cmd_serial = [
        serial_exe,
        "synthetic",
        str(W),
        str(H),
        serial_out,
    ]
    ret = subprocess.call(cmd_serial)
    if ret != 0:
        raise RuntimeError(f"  Serial executable failed with code {ret}")

    # Run CUDA in synthetic mode
    print("  Running CUDA (synthetic mode) ...")
    cmd_cuda = [
        cuda_exe,
        "synthetic",
        str(W),
        str(H),
        cuda_out,
    ]
    ret = subprocess.call(cmd_cuda)
    if ret != 0:
        raise RuntimeError(f"  CUDA executable failed with code {ret}")

    # Compare outputs
    print("  Comparing serial vs CUDA output ...")
    compare_images(serial_out, cuda_out, tol)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare Laplacian pyramid blend: serial vs CUDA (synthetic mode)."
    )
    parser.add_argument("serial_exe", help="Path to lp_blend_serial executable")
    parser.add_argument("cuda_exe", help="Path to lp_blend_cuda executable")
    parser.add_argument(
        "--tol", type=float, default=1e-4, help="Tolerance for pixel differences"
    )
    args = parser.parse_args()

    # Match your C++ tests: small=64x64, large=512x512
    run_size_test(args.serial_exe, args.cuda_exe, 64, 64, tol=args.tol)
    run_size_test(args.serial_exe, args.cuda_exe, 512, 512, tol=args.tol)

    # Optional additional sizes
    extra_sizes = [(128, 64), (320, 240), (1024, 768)]
    for W, H in extra_sizes:
        run_size_test(args.serial_exe, args.cuda_exe, W, H, tol=args.tol)

    print("\nAll serial vs CUDA correctness tests PASSED.")


if __name__ == "__main__":
    main()