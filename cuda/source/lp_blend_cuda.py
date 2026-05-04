#!/usr/bin/env python3
"""
lp_blend_cuda.py

Laplacian pyramid blending of two grayscale images, with Gaussian blurs
offloaded to the GPU via Numba CUDA.

Modes:
  File mode:
    python lp_blend_cuda.py imgA.pgm imgB.pgm output.pgm

  Synthetic mode (no input files):
    python lp_blend_cuda.py synthetic WIDTH HEIGHT output.pgm
"""

import sys
import time
import math
import numpy as np
import numba
from numba import cuda, float32


# ---------------- PGM I/O ----------------

def read_pgm(filename):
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
            # width on this line, height on next
            width = int(parts[0])
            height = int(f.readline().strip())
            maxval = int(f.readline().strip())

        data = np.frombuffer(f.read(width * height), dtype=np.uint8)
        img = data.reshape((height, width)).astype(np.float32)
        return img, width, height


def write_pgm(filename, img):
    img_clamped = np.clip(img, 0.0, 255.0).astype(np.uint8)
    h, w = img_clamped.shape
    with open(filename, "wb") as f:
        f.write(b"P5\n")
        f.write(f"{w} {h}\n255\n".encode("ascii"))
        f.write(img_clamped.tobytes())


# ---------------- Gaussian kernel & CUDA blur ----------------

def make_gaussian5x5():
    k = np.array([
        [1,  4,  6,  4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1,  4,  6,  4, 1],
    ], dtype=np.float32)
    k /= k.sum()
    return k


TPB = 16  # threads per block in each dimension

# Global Gaussian kernel on host and device (initialized once)
GAUSS5x5 = make_gaussian5x5()
D_GAUSS5x5 = cuda.to_device(GAUSS5x5)


@cuda.jit
def gaussian5x5_kernel(input_img, output_img, height, width, kernel):
    y, x = cuda.grid(2)
    if y < height and x < width:
        acc = 0.0
        for ky in range(5):
            iy = y + ky - 2
            if 0 <= iy < height:
                for kx in range(5):
                    ix = x + kx - 2
                    if 0 <= ix < width:
                        acc += input_img[iy, ix] * kernel[ky, kx]
        output_img[y, x] = acc


def gaussian_blur_gpu(img_np):
    """
    Blur a 2D float32 image using the 5x5 Gaussian on the GPU.
    Minimizes repeated allocations via a small cache keyed by shape.
    """
    img_np = np.ascontiguousarray(img_np, dtype=np.float32)
    h, w = img_np.shape

    cache = getattr(gaussian_blur_gpu, "_cache", None)
    if cache is None or cache["shape"] != (h, w):
        d_in = cuda.device_array((h, w), dtype=np.float32)
        d_out = cuda.device_array((h, w), dtype=np.float32)
        gaussian_blur_gpu._cache = {
            "shape": (h, w),
            "d_in": d_in,
            "d_out": d_out,
        }
    else:
        d_in = cache["d_in"]
        d_out = cache["d_out"]

    # Copy input to device
    d_in.copy_to_device(img_np)

    blocks_x = math.ceil(w / TPB)
    blocks_y = math.ceil(h / TPB)
    grid = (blocks_y, blocks_x)
    block = (TPB, TPB)

    gaussian5x5_kernel[grid, block](d_in, d_out, h, w, D_GAUSS5x5)
    cuda.synchronize()

    return d_out.copy_to_host()


# ---------------- Helpers: downsample, upsample, pyramids ----------------

def downsample2(img):
    """
    Downsample by factor 2 with nearest-neighbor (matching C++ min(2*y, h-1)).
    Vectorized NumPy version.
    """
    h, w = img.shape
    out_h = max(1, h // 2)
    out_w = max(1, w // 2)
    ys = np.minimum(2 * np.arange(out_h, dtype=np.int32), h - 1)
    xs = np.minimum(2 * np.arange(out_w, dtype=np.int32), w - 1)
    return img[np.ix_(ys, xs)].astype(np.float32, copy=True)


def upsample2(img, target_h, target_w):
    """
    Upsample to (target_h, target_w) with nearest-neighbor
    (matching C++ min(y//2, h-1) semantics). Vectorized.
    """
    h, w = img.shape
    ys = np.minimum((np.arange(target_h, dtype=np.int32) // 2), h - 1)
    xs = np.minimum((np.arange(target_w, dtype=np.int32) // 2), w - 1)
    return img[np.ix_(ys, xs)].astype(np.float32, copy=True)


def make_left_right_mask(w, h):
    M = np.zeros((h, w), dtype=np.float32)
    mid = w // 2
    M[:, :mid] = 1.0
    M[:, mid:] = 0.0
    return M


def compute_levels(W, H, max_levels=5):
    tmpW, tmpH = W, H
    levels = 1
    while tmpW > 1 and tmpH > 1 and levels < max_levels:
        tmpW //= 2
        tmpH //= 2
        levels += 1
    return levels


def build_gaussian_pyramid_cuda(base, levels):
    """
    Build Gaussian pyramid using GPU blur, but keeping levels as host arrays.
    """
    G = []
    current = base.astype(np.float32, copy=True)
    for l in range(levels):
        blurred = gaussian_blur_gpu(current)
        G.append(blurred)
        if l < levels - 1:
            current = downsample2(blurred)
    return G


def build_laplacian_pyramid(G):
    """
    Build Laplacian pyramid:
      L[l] = G[l] - GaussianBlur(upsample(G[l+1])).
    The blur is done on the GPU via gaussian_blur_gpu.
    """
    L = []
    Llevels = len(G)
    for l in range(Llevels - 1):
        gl = G[l]
        gh = G[l + 1]
        H, W = gl.shape
        up = upsample2(gh, H, W)
        up_blur = gaussian_blur_gpu(up)
        L.append(gl - up_blur)
    L.append(G[-1])  # top level
    return L


def blend_laplacian_pyramids(LA, LB, GM):
    return [GM[l] * LA[l] + (1.0 - GM[l]) * LB[l] for l in range(len(LA))]


def reconstruct_from_laplacian(L):
    """
    Reconstruct image from Laplacian pyramid:
      recon_{l} = GaussianBlur(upsample(recon_{l+1})) + L[l]
    using GPU blur.
    """
    recon = L[-1]
    for l in range(len(L) - 2, -1, -1):
        Ll = L[l]
        H, W = Ll.shape
        up = upsample2(recon, H, W)
        up_blur = gaussian_blur_gpu(up)
        recon = up_blur + Ll
    return recon


def laplacian_blend_cuda(A, B):
    H, W = A.shape
    levels = compute_levels(W, H, max_levels=5)

    M = make_left_right_mask(W, H)

    GA = build_gaussian_pyramid_cuda(A, levels)
    GB = build_gaussian_pyramid_cuda(B, levels)
    GM = build_gaussian_pyramid_cuda(M, levels)

    LA = build_laplacian_pyramid(GA)
    LB = build_laplacian_pyramid(GB)
    LC = blend_laplacian_pyramids(LA, LB, GM)

    blended = reconstruct_from_laplacian(LC)
    return blended


# ---------------- Synthetic images ----------------

def make_synthetic_pair(W, H):
    """
    Same as the C++ serial version:
      A: radial gradient
      B: (x + 2*y) % 256
    Vectorized NumPy implementation.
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

def main():
    # Support optional --nowrite flag at the end
    args = sys.argv[1:]
    do_write = True
    if args and args[-1] == "--nowrite":
        do_write = False
        args = args[:-1]

    if not ((len(args) == 3) or (len(args) == 4 and args[0] == "synthetic")):
        print("Usage:")
        print(f"  File mode:      {sys.argv[0]} imgA.pgm imgB.pgm output.pgm [--nowrite]")
        print(f"  Synthetic mode: {sys.argv[0]} synthetic WIDTH HEIGHT output.pgm [--nowrite]")
        sys.exit(1)

    synthetic_mode = (len(args) == 4 and args[0] == "synthetic")

    if synthetic_mode:
        # args: ["synthetic", W, H, out_file]
        W = int(args[1])
        H = int(args[2])
        out_file = args[3]
        if W <= 0 or H <= 0:
            print("Invalid synthetic size.")
            sys.exit(1)
        A, B = make_synthetic_pair(W, H)
    else:
        # args: [imgA, imgB, out_file]
        imgA_file = args[0]
        imgB_file = args[1]
        out_file  = args[2]

        A, wA, hA = read_pgm(imgA_file)
        B, wB, hB = read_pgm(imgB_file)
        if wA != wB or hA != hB:
            print("Input images must have same dimensions")
            sys.exit(1)
        A = A.astype(np.float32)
        B = B.astype(np.float32)
        W, H = wA, hA

    # Warm-up: JIT compile kernel once, outside timing
    _ = gaussian_blur_gpu(A[: min(H, 8), : min(W, 8)])

    t0 = time.perf_counter()
    blended = laplacian_blend_cuda(A, B)
    t1 = time.perf_counter()

    if do_write:
        write_pgm(out_file, blended)
        print(f"Wrote blended image to {out_file}")
    else:
        print("Skipping write_pgm (nowrite mode).")

    print(f"CUDA Laplacian pyramid blend time: {(t1 - t0) * 1000.0:.3f} ms")

if __name__ == "__main__":
    main()