#!/usr/bin/env python3
"""
lp_blend_cuda.py

Laplacian pyramid blending of two grayscale images, with Gaussian blurs
offloaded to the GPU via Numba CUDA.

Modes:
  File mode:
    python lp_blend_cuda.py imgA.pgm imgB.pgm output.pgm

  Synthetic mode (no output write, just timing):
    python lp_blend_cuda.py synthetic WIDTH HEIGHT output.pgm

Both images must be PGM (P5) grayscale in file mode.
"""

import sys
import time
import math
import numpy as np
from numba import cuda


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
    img_np = img_np.astype(np.float32, copy=False)
    h, w = img_np.shape

    d_in = cuda.to_device(img_np)
    d_out = cuda.device_array_like(d_in)
    k = make_gaussian5x5()
    d_k = cuda.to_device(k)

    blocks_x = math.ceil(w / TPB)
    blocks_y = math.ceil(h / TPB)
    grid = (blocks_y, blocks_x)
    block = (TPB, TPB)

    gaussian5x5_kernel[grid, block](d_in, d_out, h, w, d_k)
    cuda.synchronize()

    return d_out.copy_to_host()


# ---------------- CPU helpers: downsample, upsample, pyramids ----------------

def downsample2(img):
    h, w = img.shape
    out_h = max(1, h // 2)
    out_w = max(1, w // 2)
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for y in range(out_h):
        for x in range(out_w):
            iy = min(2 * y, h - 1)
            ix = min(2 * x, w - 1)
            out[y, x] = img[iy, ix]
    return out


def upsample2(img, target_h, target_w):
    h, w = img.shape
    out = np.zeros((target_h, target_w), dtype=np.float32)
    for y in range(target_h):
        for x in range(target_w):
            iy = min(y // 2, h - 1)
            ix = min(x // 2, w - 1)
            out[y, x] = img[iy, ix]
    return out


def make_left_right_mask(w, h):
    M = np.zeros((h, w), dtype=np.float32)
    mid = w // 2
    M[:, :mid] = 1.0
    M[:, mid:] = 0.0
    return M


def build_gaussian_pyramid_cuda(base, levels):
    G = []
    current = base
    for l in range(levels):
        blurred = gaussian_blur_gpu(current)
        G.append(blurred)
        if l < levels - 1:
            current = downsample2(blurred)
    return G


def build_laplacian_pyramid(G):
    L = []
    gauss = make_gaussian5x5()
    kH, kW = gauss.shape
    kCy, kCx = kH // 2, kW // 2

    Llevels = len(G)
    for l in range(Llevels - 1):
        gl = G[l]
        gh = G[l + 1]
        H, W = gl.shape
        up = upsample2(gh, H, W)

        # blur upsampled image on CPU
        up_blur = np.zeros_like(gl, dtype=np.float32)
        for y in range(H):
            for x in range(W):
                s = 0.0
                for ky in range(kH):
                    iy = y + (ky - kCy)
                    if 0 <= iy < H:
                        for kx in range(kW):
                            ix = x + (kx - kCx)
                            if 0 <= ix < W:
                                s += up[iy, ix] * gauss[ky, kx]
                up_blur[y, x] = s

        L.append(gl - up_blur)

    # Top level
    L.append(G[-1])
    return L


def blend_laplacian_pyramids(LA, LB, GM):
    L = []
    for l in range(len(LA)):
        L.append(GM[l] * LA[l] + (1.0 - GM[l]) * LB[l])
    return L


def reconstruct_from_laplacian(L):
    gauss = make_gaussian5x5()
    kH, kW = gauss.shape
    kCy, kCx = kH // 2, kW // 2

    recon = L[-1]
    for l in range(len(L) - 2, -1, -1):
        Ll = L[l]
        H, W = Ll.shape
        up = upsample2(recon, H, W)

        up_blur = np.zeros_like(Ll, dtype=np.float32)
        for y in range(H):
            for x in range(W):
                s = 0.0
                for ky in range(kH):
                    iy = y + (ky - kCy)
                    if 0 <= iy < H:
                        for kx in range(kW):
                            ix = x + (kx - kCx)
                            if 0 <= ix < W:
                                s += up[iy, ix] * gauss[ky, kx]
                up_blur[y, x] = s

        recon = up_blur + Ll
    return recon


def compute_levels(W, H, max_levels=5):
    tmpW, tmpH = W, H
    levels = 1
    while tmpW > 1 and tmpH > 1 and levels < max_levels:
        tmpW //= 2
        tmpH //= 2
        levels += 1
    return levels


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


# ---------------- Main ----------------

def make_synthetic_pair(W, H):
    A = np.zeros((H, W), dtype=np.float32)
    B = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            dx = x - W / 2.0
            dy = y - H / 2.0
            r  = math.sqrt(dx * dx + dy * dy)
            A[y, x] = max(0.0, 255.0 - r)
            B[y, x] = float((x + 2 * y) % 256)
    return A, B


def main():
    if not ((len(sys.argv) == 4) or (len(sys.argv) == 5 and sys.argv[1] == "synthetic")):
        print("Usage:")
        print(f"  File mode:      {sys.argv[0]} imgA.pgm imgB.pgm output.pgm")
        print(f"  Synthetic mode: {sys.argv[0]} synthetic WIDTH HEIGHT output.pgm")
        sys.exit(1)

    synthetic_mode = (len(sys.argv) == 5 and sys.argv[1] == "synthetic")

    if synthetic_mode:
        W = int(sys.argv[2])
        H = int(sys.argv[3])
        out_file = sys.argv[4]  # ignored
        if W <= 0 or H <= 0:
            print("Invalid synthetic size.")
            sys.exit(1)
        A, B = make_synthetic_pair(W, H)
    else:
        imgA_file = sys.argv[1]
        imgB_file = sys.argv[2]
        out_file  = sys.argv[3]

        A, wA, hA = read_pgm(imgA_file)
        B, wB, hB = read_pgm(imgB_file)
        if wA != wB or hA != hB:
            print("Input images must have same dimensions")
            sys.exit(1)
        A = A.astype(np.float32)
        B = B.astype(np.float32)
        W, H = wA, hA

    t0 = time.perf_counter()
    blended = laplacian_blend_cuda(A, B)
    t1 = time.perf_counter()

    if not synthetic_mode:
        write_pgm(out_file, blended)
        print(f"Wrote blended image to {out_file}")

    print(f"CUDA Laplacian pyramid blend time: {(t1 - t0) * 1000.0:.3f} ms")


if __name__ == "__main__":
    main()