#!/bin/bash
#SBATCH --job-name=lp_serial
#SBATCH --output=lp_serial.%j.out
#SBATCH --error=lp_serial.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --mem=2G

# Optional: load a compiler module (adjust for your environment)
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

cd "$SLURM_SUBMIT_DIR"

g++ -O2 source/laplacian_pyramid_blend_serial.cpp -o lp_blend_serial

# Input images (must be in the same directory as this script or adjust the paths)
IMG_A="fore_pyramid.pgm"
IMG_B="back_pyramid.pgm"
OUT_IMG="blended_serial.pgm"

echo "=== Example run on real images ==="
srun ./lp_blend_serial "${IMG_A}" "${IMG_B}" "${OUT_IMG}"

# 2) Performance runs on synthetic images of increasing size
#    In synthetic mode we skip writing the output (per your code change).

echo
echo "=== Synthetic performance runs ==="
# You can adjust or extend this list as needed
for SZ in 256 512 1024 2048
do
    echo
    echo "Running synthetic ${SZ}x${SZ}..."
    # Output filename is ignored in synthetic mode (no PGM written),
    # but we must still pass something.
    for i in {1..5}; do
        srun ./lp_blend_serial synthetic ${SZ} ${SZ} "synthetic_${SZ}.pgm"
    done
done