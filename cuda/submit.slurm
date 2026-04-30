#!/bin/bash
#SBATCH --job-name=lp_blend_test
#SBATCH --output=lp_blend_test.%j.out
#SBATCH --error=lp_blend_test.%j.err
#SBATCH --partition=gpu        # or your cluster's GPU partition
#SBATCH --gres=gpu:1           # we assume your CUDA Python needs a GPU
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

# Load compiler module if your cluster uses modules (adjust as needed)
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate /shared/home/yuw851/miniconda3/envs/numba-env

g++ -O2 source/laplacian_pyramid_blend_serial.cpp -o lp_blend_serial

PYTHON=$HOME/miniconda3/envs/numba-env/bin/python

# ---- user config ----
SERIAL_EXE=./lp_blend_serial       # <-- C++ binary
CUDA_PY="source/lp_blend_cuda.py"          # <-- Python CUDA script
TOL=2.0
OUTDIR=lp_blend_outputs       # or some other scratch dir

echo "DEBUG which python: $(which python)"
echo "DEBUG python -c 'import numba' ..."
$PYTHON -c "import numba; print('Numba OK in job:', numba.__version__)"
# ---------------------

set -euo pipefail

# List of sizes to test: "W H"
SIZES=(
  "64 64"
  "512 512"
)

echo "Using output directory: $OUTDIR"
echo "Serial exe: $SERIAL_EXE"
echo "CUDA   py : $CUDA_PY"
echo "Python   : $PYTHON"
echo "Tolerance:  $TOL"
echo

for sz in "${SIZES[@]}"; do
  W=$(echo "$sz" | awk '{print $1}')
  H=$(echo "$sz" | awk '{print $2}')
  PREFIX="$OUTDIR/test_${W}x${H}"
  SERIAL_OUT="${PREFIX}_serial.pgm"
  CUDA_OUT="${PREFIX}_cuda.pgm"

  echo "=== Size ${W}x${H} ==="

  echo "  Running serial (synthetic mode) ..."
  srun --ntasks=1 "$SERIAL_EXE" synthetic "$W" "$H" "$SERIAL_OUT"

  echo "  Running CUDA Python (synthetic mode) ..."
  srun --ntasks=1 "$PYTHON" "$CUDA_PY" synthetic "$W" "$H" "$CUDA_OUT"

  echo "  Comparing outputs ..."
  $PYTHON - "$SERIAL_OUT" "$CUDA_OUT" "$TOL" << 'EOF'
  
import sys
import numpy as np

file1, file2, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])

def read_pgm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P5":
            raise ValueError(f"{path}: not P5 PGM")
        # Read next non-comment line (width/height)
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

SIZES=(
  "256 256"
  "512 512"
  "1024 1024"
  "2048 2048"
)

echo "Benchmarking CUDA Laplacian blend (synthetic, nowrite)"
echo "Python: $PYTHON"
echo "Script: $CUDA_PY"
echo

for sz in "${SIZES[@]}"; do
  W=$(echo "$sz" | awk '{print $1}')
  H=$(echo "$sz" | awk '{print $2}')
  echo "=== Size ${W}x${H} ==="
  # Output filename is ignored in nowrite mode, but required by CLI
  for i in {1..5}; do
    srun --ntasks=1 "$PYTHON" "$CUDA_PY" synthetic "$W" "$H" dummy.pgm --nowrite
    echo
  done
done

echo "All serial vs CUDA tests completed successfully."