#!/bin/bash
#SBATCH --job-name=lp_blend_mpi_perf
#SBATCH --output=lp_blend_mpi_perf.%j.out
#SBATCH --error=lp_blend_mpi_perf.%j.err
#SBATCH --nodes=2                    # at least 2 nodes, per spec
#SBATCH --ntasks=2                    # total MPI ranks (e.g., 4 per node if 2 nodes)
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mem=8G

# Load compiler module if your cluster uses modules (adjust as needed)
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

g++    -O2 source/laplacian_pyramid_blend_serial.cpp -o lp_blend_serial
mpicxx -O2 source/laplacian_pyramid_blend_mpi.cpp -o lp_blend_mpi

# Build the correctness tester
g++ -O2 -std=c++17 source/test_mpi_vs_serial.cpp -o test_mpi_vs_serial

echo "Running MPI vs serial correctness tests..."
# NP must match or be <= --ntasks
NP=$SLURM_NTASKS          # this is 8 in your current script
./test_mpi_vs_serial ./lp_blend_serial ./lp_blend_mpi ${NP}

#Synthetic performance runs: multiple sizes
echo
echo "=== MPI Laplacian pyramid synthetic performance runs ==="
echo "Using $SLURM_NTASKS MPI ranks across $SLURM_JOB_NUM_NODES nodes."

# Image sizes to test (you can add/remove sizes as you like)
SIZES=(256 512 1024 2048)

for SZ in "${SIZES[@]}"; do
    echo
    echo "---- Image size: ${SZ}x${SZ} ----"
    for i in {1..5}; do
    # Synthetic mode: WIDTH HEIGHT output.pgm (output ignored; code should skip write in synthetic mode)
        srun ./lp_blend_mpi synthetic ${SZ} ${SZ} "synthetic_${SZ}.pgm"
    done
done