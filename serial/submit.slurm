#!/bin/bash
#SBATCH --job-name=img_conv_serial
#SBATCH --output=img_conv_serial.%j.out
#SBATCH --error=img_conv_serial.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --mem=2G

# Optional: load a compiler module (adjust for your environment)
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

# Compile the serial code
g++ -O2 source/image_convolution_serial.cpp -o img_conv_serial

# Run on the provided image with a sample filter (blur)
./img_conv_serial img.pgm output_edges.pgm sobelmag