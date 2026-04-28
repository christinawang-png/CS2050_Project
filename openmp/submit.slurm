#!/bin/bash
#SBATCH --job-name=img_conv_omp
#SBATCH --output=img_conv_omp.%j.out
#SBATCH --error=img_conv_omp.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16       # maximum threads you want to test
#SBATCH --time=00:05:00
#SBATCH --mem=2G

# Load compiler module if your cluster uses modules (adjust as needed)
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

# Compile the OpenMP code
g++ -O2 -fopenmp source/image_convolution_omp.cpp -o img_conv_omp

# Input image and a sample filter
INPUT_IMAGE="img.pgm"
FILTER="sobelmag"   # edge magnitude using Sobel operator

echo "Running OpenMP image convolution on ${INPUT_IMAGE} with filter=${FILTER}"

for t in 1 2 4 8 16
do
    echo
    echo "==========================================="
    echo "Running with OMP_NUM_THREADS=${t}"
    echo "==========================================="

    export OMP_NUM_THREADS=${t}
    srun ./img_conv_omp "${INPUT_IMAGE}" "output_${FILTER}_${t}t.pgm" "${FILTER}"
done