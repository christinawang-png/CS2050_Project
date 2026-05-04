#!/bin/bash
#SBATCH --job-name=lp_pyramid_omp
#SBATCH --output=lp_pyramid_omp.%j.out
#SBATCH --error=lp_pyramid_omp.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16       # maximum threads you want to test
#SBATCH --time=00:05:00
#SBATCH --mem=2G

# Load compiler module if your cluster uses modules (adjust as needed)
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

g++ -O2 source/laplacian_pyramid_blend_serial.cpp -o lp_blend_serial
g++ -O2 -fopenmp source/laplacian_pyramid_blend_omp.cpp -o lp_blend_omp

# Build the tester
g++ -O2 source/test_omp_vs_serial.cpp -o test_omp_vs_serial

echo "Running synthetic correctness tests for Laplacian pyramid blend (OpenMP)..."

# Run correctness tests
./test_omp_vs_serial ./lp_blend_serial ./lp_blend_omp

# Input images (must be in the same directory as this script or adjust the paths)
IMG_A="fore_pyramid.pgm"
IMG_B="back_pyramid.pgm"
OUT_EXAMPLE="blended_serial.pgm"

echo "=== Example OpenMP run on real images (OMP_NUM_THREADS=4) ==="
export OMP_NUM_THREADS=4
srun ./lp_blend_omp "${IMG_A}" "${IMG_B}" "${OUT_EXAMPLE}"

# 2) Synthetic performance runs: multiple sizes × multiple thread counts
echo
echo "=== Synthetic OpenMP performance runs for Strong Scaling ==="

SIZES=(256 512 1024 2048)
THREADS=(1 2 4 8 16)

for SZ in "${SIZES[@]}"; do
    echo
    echo "---- Image size: ${SZ}x${SZ} ----"
    for T in "${THREADS[@]}"; do
        echo
        echo "Running synthetic ${SZ}x${SZ} with OMP_NUM_THREADS=${T}..."
        export OMP_NUM_THREADS=${T}
        # Output filename is ignored in synthetic mode if your code skips write there;
        # we still pass something as argv[4].
        for i in {1..5}; do
            srun ./lp_blend_omp synthetic ${SZ} ${SZ} "outputs/synth_${SZ}_${T}t.pgm"
        done
    done
done


echo
echo "=== Synthetic OpenMP performance runs for Weak Scaling ==="

for SZ in "${SIZES[@]}"; do
    echo
    echo "---- Image size: 1024x${SZ} ----"
    for T in "${THREADS[@]}"; do
        echo
        echo "Running synthetic 1024x${SZ} with OMP_NUM_THREADS=${T}..."
        export OMP_NUM_THREADS=${T}
        # Output filename is ignored in synthetic mode if your code skips write there;
        # we still pass something as argv[4].
        for i in {1..5}; do
            srun ./lp_blend_omp synthetic 1024 ${SZ} "outputs/synth_${SZ}_${T}t.pgm"
        done
    done
done
