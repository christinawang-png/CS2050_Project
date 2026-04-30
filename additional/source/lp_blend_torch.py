#!/usr/bin/env python3
"""
lp_blend_torch.py

Laplacian pyramid blending using PyTorch tensors.

Modes:
  File mode:
    python lp_blend_torch.py imgA.pgm imgB.pgm output.pgm [--device cpu|cuda] [--nowrite]

  Synthetic mode:
    python lp_blend_torch.py synthetic WIDTH HEIGHT output.pgm [--device cpu|cuda] [--nowrite]
"""

import sys
import time
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F


# ---------------- PGM I/O (NumPy) ----------------

def read_pgm_np(filename):
    with open(filename, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P5":
            raise ValueError(f"Unsupported PGM format in {filename}, expected P5")

        # Skip comments
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()

        # Width, height
        parts = line.split()
        if len(parts) == 2:
            width = int(parts[0])
            height = int(parts[1])
            maxval = int(f.readline().strip())
        else:
            width = int(parts[0])
            height = int(f.readline().strip())
            maxval = int(f.readline().strip())

        data = np.frombuffer(f.read(width * height), dtype=np.uint8)
        img = data.reshape((height, width)).astype(np.float32)
        return img, width, height


def write_pgm_np(filename, img_np):
    img_clamped = np.clip(img_np, 0.0, 255.0).astype(np.uint8)
    h, w = img_clamped.shape
    with open(filename, "wb") as f:
        f.write(b"P5\n")
        f.write(f"{w} {h}\n255\n".encode("ascii"))
        f.write(img_clamped.tobytes())


# ---------------- Torch helpers ----------------

def make_gaussian5x5_torch(device):
    k = torch.tensor([
        [1,  4,  6,  4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1,  4,  6,  4, 1],
    ], dtype=torch.float32, device=device)
    k /= k.sum()
    # Shape for conv2d: (out_channels, in_channels, kH, kW), here 1x1
    k = k.view(1, 1, 5, 5)
    return k


def gaussian_blur_torch(img, kernel):
    """
    img: tensor [H,W] or [N,C,H,W]
    kernel: [1,1,5,5] on same device
    returns tensor with same shape as img
    """
    if img.dim() == 2:
        x = img.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    elif img.dim() == 4:
        x = img
    else:
        raise ValueError("img must be 2D or 4D")

    padding = 2  # 5x5 kernel
    y = F.conv2d(x, kernel, padding=padding)

    if img.dim() == 2:
        return y.squeeze(0).squeeze(0)
    else:
        return y


def downsample2_torch(img):
    """
    Downsample by factor 2 with nearest neighbor, matching C++ semantics
    (min(2*y, H-1), min(2*x, W-1)).
    img: [H,W] tensor
    """
    H, W = img.shape
    out_h = max(1, H // 2)
    out_w = max(1, W // 2)
    ys = torch.clamp(2 * torch.arange(out_h, device=img.device), max=H - 1)
    xs = torch.clamp(2 * torch.arange(out_w, device=img.device), max=W - 1)
    return img.index_select(0, ys).index_select(1, xs)


def upsample2_torch(img, target_h, target_w):
    """
    Upsample to (target_h, target_w) with nearest neighbor,
    matching C++ semantics (min(y//2, H-1)).
    img: [H,W] tensor
    """
    H, W = img.shape
    ys = torch.clamp(torch.arange(target_h, device=img.device) // 2, max=H - 1)
    xs = torch.clamp(torch.arange(target_w, device=img.device) // 2, max=W - 1)
    return img.index_select(0, ys).index_select(1, xs)


def make_left_right_mask_torch(W, H, device):
    M = torch.zeros((H, W), dtype=torch.float32, device=device)
    mid = W // 2
    M[:, :mid] = 1.0
    return M


def compute_levels(W, H, max_levels=5):
    tmpW, tmpH = W, H
    levels = 1
    while tmpW > 1 and tmpH > 1 and levels < max_levels:
        tmpW //= 2
        tmpH //= 2
        levels += 1
    return levels


def build_gaussian_pyramid_torch(base, levels, kernel):
    """
    base: [H,W] tensor
    returns list of [H_l, W_l] tensors (blurred images)
    """
    G = []
    current = base
    for l in range(levels):
        blurred = gaussian_blur_torch(current, kernel)
        G.append(blurred)
        if l < levels - 1:
            current = downsample2_torch(blurred)
    return G


def build_laplacian_pyramid_torch(G, kernel):
    """
    G: list of Gaussian pyramid images [H_l, W_l]
    returns list of Laplacian levels [H_l, W_l]
    """
    L = []
    Llevels = len(G)
    for l in range(Llevels - 1):
        gl = G[l]
        gh = G[l + 1]
        H, W = gl.shape
        up = upsample2_torch(gh, H, W)
        up_blur = gaussian_blur_torch(up, kernel)
        L.append(gl - up_blur)
    L.append(G[-1])  # top level
    return L


def blend_laplacian_pyramids_torch(LA, LB, GM):
    """
    LA, LB, GM: lists of [H_l, W_l] tensors
    """
    return [GM[l] * LA[l] + (1.0 - GM[l]) * LB[l] for l in range(len(LA))]


def reconstruct_from_laplacian_torch(L, kernel):
    """
    L: list of [H_l, W_l] tensors
    """
    recon = L[-1]
    for l in range(len(L) - 2, -1, -1):
        Ll = L[l]
        H, W = Ll.shape
        up = upsample2_torch(recon, H, W)
        up_blur = gaussian_blur_torch(up, kernel)
        recon = up_blur + Ll
    return recon


def laplacian_blend_torch(A_np, B_np, device):
    """
    A_np, B_np: NumPy arrays [H,W], float32
    returns blended NumPy array [H,W], float32
    """
    H, W = A_np.shape
    levels = compute_levels(W, H, max_levels=5)

    # Move to torch/device
    A = torch.from_numpy(A_np).to(device=device, dtype=torch.float32)
    B = torch.from_numpy(B_np).to(device=device, dtype=torch.float32)
    M = make_left_right_mask_torch(W, H, device)

    kernel = make_gaussian5x5_torch(device)

    GA = build_gaussian_pyramid_torch(A, levels, kernel)
    GB = build_gaussian_pyramid_torch(B, levels, kernel)
    GM = build_gaussian_pyramid_torch(M, levels, kernel)

    LA = build_laplacian_pyramid_torch(GA, kernel)
    LB = build_laplacian_pyramid_torch(GB, kernel)
    LC = blend_laplacian_pyramids_torch(LA, LB, GM)

    blended = reconstruct_from_laplacian_torch(LC, kernel)

    return blended.detach().cpu().numpy().astype(np.float32)


# ---------------- Synthetic images ----------------

def make_synthetic_pair_np(W, H):
    """
    Same synthetic as C++:
      A: radial gradient
      B: (x + 2*y) % 256
    """
    y = np.arange(H, dtype=np.float32)[:, None]
    x = np.arange(W, dtype=np.float32)[None, :]

    dx = x - W / 2.0
    dy = y - H / 2.0
    r = np.sqrt(dx * dx + dy * dy)
    A = np.maximum(0.0, 255.0 - r).astype(np.float32)

    B = ((x + 2.0 * y) % 256.0).astype(np.float32)
    return A, B


# ---------------- Main ----------------

def parse_args():
    parser = argparse.ArgumentParser(description="Laplacian pyramid blend with PyTorch")
    parser.add_argument("mode_or_a", help="imgA.pgm or 'synthetic'")
    parser.add_argument("b_or_w", help="imgB.pgm or WIDTH (synthetic)")
    parser.add_argument("out_or_h", help="output.pgm or HEIGHT (synthetic)")
    parser.add_argument("maybe_out", nargs="?", help="output.pgm in synthetic mode")

    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="Device to run on (default: cuda if available, else cpu)")
    parser.add_argument("--nowrite", action="store_true",
                        help="If set, skip writing PGM (timing only)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available; falling back to CPU.")
        device = "cpu"

    # Interpret positional args
    synthetic_mode = (args.mode_or_a == "synthetic")
    if synthetic_mode:
        if args.maybe_out is None:
            print("Usage (synthetic): lp_blend_torch.py synthetic W H output.pgm [--device ...] [--nowrite]")
            sys.exit(1)
        W = int(args.b_or_w)
        H = int(args.out_or_h)
        out_file = args.maybe_out
        if W <= 0 or H <= 0:
            print("Invalid synthetic size.")
            sys.exit(1)
        A_np, B_np = make_synthetic_pair_np(W, H)
    else:
        # File mode
        imgA_file = args.mode_or_a
        imgB_file = args.b_or_w
        out_file  = args.out_or_h

        A_np, wA, hA = read_pgm_np(imgA_file)
        B_np, wB, hB = read_pgm_np(imgB_file)
        if wA != wB or hA != hB:
            print("Input images must have same dimensions")
            sys.exit(1)
        W, H = wA, hA

    # Warm-up (small patch) to JIT conv2d, etc.
    A_small = A_np[: min(H, 16), : min(W, 16)]
    B_small = B_np[: min(H, 16), : min(W, 16)]
    _ = laplacian_blend_torch(A_small, B_small, device=device)

    t0 = time.perf_counter()
    blended_np = laplacian_blend_torch(A_np, B_np, device=device)
    t1 = time.perf_counter()

    if not args.nowrite:
        write_pgm_np(out_file, blended_np)
        print(f"Wrote blended image to {out_file}")
    else:
        print("Skipping write_pgm (nowrite mode).")

    print(f"PyTorch Laplacian pyramid blend time ({device}): {(t1 - t0) * 1000.0:.3f} ms")


if __name__ == "__main__":
    main()