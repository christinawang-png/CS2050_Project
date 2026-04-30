#!/bin/bash
#SBATCH --job-name=lp_blend_torch
#SBATCH --output=lp_blend_torch.%j.out
#SBATCH --error=lp_blend_torch.%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

# --- 1) Spack env for C++ compile ---
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

# Compile serial implementation
g++ -O2 source/laplacian_pyramid_blend_serial.cpp -o lp_blend_serial

spack env deactivate

# --- 2) Conda env for PyTorch ---
# (env name/path: change if needed)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torch-env

PYTHON=python
TORCH_PY=source/lp_blend_torch.py

# --- 3) Correctness test: serial vs PyTorch (synthetic) ---
TOL=2
OUTDIR=${SLURM_TMPDIR:-$PWD/lp_blend_torch_outputs}
mkdir -p "$OUTDIR"

echo "Serial exe : ./lp_blend_serial"
echo "PyTorch    : $TORCH_PY"
echo "Python     : $(which $PYTHON)"
echo "Output dir : $OUTDIR"
echo

SIZES=(
  "64 64"
  "512 512"
)

for sz in "${SIZES[@]}"; do
  W=$(echo "$sz" | awk '{print $1}')
  H=$(echo "$sz" | awk '{print $2}')
  PREFIX="$OUTDIR/test_${W}x${H}"
  SERIAL_OUT="${PREFIX}_serial.pgm"
  TORCH_OUT="${PREFIX}_torch.pgm"

  echo "=== Size ${W}x${H} ==="

  echo "  Running serial (synthetic)..."
  ./lp_blend_serial synthetic "$W" "$H" "$SERIAL_OUT"

  echo "  Running PyTorch (synthetic, cuda if available)..."
  $PYTHON "$TORCH_PY" synthetic "$W" "$H" "$TORCH_OUT" --device cuda

  echo "  Comparing outputs..."
  $PYTHON - "$SERIAL_OUT" "$TORCH_OUT" "$TOL" << 'EOF'
import sys
import numpy as np

file1, file2, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])

def read_pgm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P5":
            raise ValueError(f"{path}: not P5 PGM")
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        parts = line.split()
        if len(parts) == 2:
            w, h = map(int, parts)
            maxval = int(f.readline())
        else:
            w = int(parts[0])
            h = int(f.readline())
            maxval = int(f.readline())
        data = np.frombuffer(f.read(w*h), dtype=np.uint8)
        img = data.astype(np.float32).reshape((h, w))
        return img, w, h

img1, w1, h1 = read_pgm(file1)
img2, w2, h2 = read_pgm(file2)

if (w1, h1) != (w2, h2):
    print(f"    Size mismatch: {file1}={w1}x{h1}, {file2}={w2}x{h2}")
    sys.exit(1)

diff = np.abs(img1 - img2)
max_diff = float(diff.max())
mismatches = int((diff > tol).sum())

print(f"    Max abs diff: {max_diff}")
print(f"    Pixels diff > {tol}: {mismatches}")
if mismatches != 0:
    print("    -> FAIL")
    sys.exit(1)
else:
    print("    -> PASS")
    sys.exit(0)
EOF

  echo
done

echo "All serial vs PyTorch tests completed successfully."

SIZES=(
  "128 128"
  "256 256"
  "512 512"
  "1024 1024"
  "2048 2048"
)

echo "Benchmarking lp_blend_torch.py (synthetic, --nowrite)"
echo "Python: $(which $PYTHON)"
echo

for sz in "${SIZES[@]}"; do
  W=$(echo "$sz" | awk '{print $1}')
  H=$(echo "$sz" | awk '{print $2}')
  echo "=== Size ${W}x${H} ==="
  for i in {1..5}; do
    # Output filename is ignored in nowrite mode, but required by CLI
    $PYTHON "$TORCH_PY" synthetic "$W" "$H" dummy.pgm --device cuda --nowrite
  done
  echo
done