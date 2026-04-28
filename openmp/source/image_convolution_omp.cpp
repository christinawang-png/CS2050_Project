// image_convolution_omp.cpp
// OpenMP 2D image convolution with simple filters (blur, sharpen, Sobel).
// Compile: g++ -O2 -fopenmp source/image_convolution_omp.cpp -o img_conv_omp
//
// Usage:
//   ./img_conv_omp input.pgm output.pgm filter
// Filters: blur, sharpen, sobelx, sobely, sobelmag

#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cmath>
#include <chrono>
#include <omp.h>

using Image = std::vector<std::vector<float>>;

// ---------------- PGM I/O (8-bit grayscale, P5) ----------------

bool readPGM(const std::string &filename, Image &img, int &width, int &height) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        std::cerr << "Could not open input file: " << filename << "\n";
        return false;
    }

    std::string magic;
    in >> magic;
    if (magic != "P5") {
        std::cerr << "Unsupported PGM format (need P5)\n";
        return false;
    }

    // Skip comments
    char ch;
    in.get(ch);
    while (in.peek() == '#') {
        std::string comment;
        std::getline(in, comment);
    }

    int maxval;
    in >> width >> height >> maxval;
    in.get(ch); // consume single whitespace

    img.assign(height, std::vector<float>(width, 0.0f));

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            unsigned char v;
            in.read(reinterpret_cast<char*>(&v), 1);
            img[y][x] = static_cast<float>(v);
        }
    }
    return true;
}

bool writePGM(const std::string &filename, const Image &img, int width, int height) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Could not open output file: " << filename << "\n";
        return false;
    }

    out << "P5\n" << width << " " << height << "\n255\n";

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float v = img[y][x];
            if (v < 0.0f)   v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            unsigned char b = static_cast<unsigned char>(v);
            out.write(reinterpret_cast<char*>(&b), 1);
        }
    }
    return true;
}

// ---------------- OpenMP 2D convolution ----------------

void convolve2D_omp(const Image &input,
                    Image &output,
                    const std::vector<std::vector<float>> &kernel)
{
    int height = (int)input.size();
    int width  = (height > 0) ? (int)input[0].size() : 0;

    int kH = (int)kernel.size();
    int kW = (kH > 0) ? (int)kernel[0].size() : 0;

    int kCenterY = kH / 2;
    int kCenterX = kW / 2;

    output.assign(height, std::vector<float>(width, 0.0f));

    // Parallelize over rows; each thread works on different y.
    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;

            for (int ky = 0; ky < kH; ++ky) {
                for (int kx = 0; kx < kW; ++kx) {
                    int iy = y + (ky - kCenterY);
                    int ix = x + (kx - kCenterX);

                    if (iy >= 0 && iy < height &&
                        ix >= 0 && ix < width) {
                        sum += input[iy][ix] * kernel[ky][kx];
                    }
                }
            }
            output[y][x] = sum;
        }
    }
}

// ---------------- Filter kernels ----------------

std::vector<std::vector<float>> makeBoxBlur3x3() {
    float v = 1.0f / 9.0f;
    return {
        {v, v, v},
        {v, v, v},
        {v, v, v}
    };
}

std::vector<std::vector<float>> makeSharpen3x3() {
    return {
        { 0, -1,  0},
        {-1,  5, -1},
        { 0, -1,  0}
    };
}

std::vector<std::vector<float>> makeSobelX() {
    return {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
}

std::vector<std::vector<float>> makeSobelY() {
    return {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };
}

// Sobel magnitude: sqrt(Gx^2 + Gy^2)
void sobelMagnitude_omp(const Image &input, Image &output) {
    Image gx, gy;
    convolve2D_omp(input, gx, makeSobelX());
    convolve2D_omp(input, gy, makeSobelY());

    int height = (int)input.size();
    int width  = (height > 0) ? (int)input[0].size() : 0;
    output.assign(height, std::vector<float>(width, 0.0f));

    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float vx = gx[y][x];
            float vy = gy[y][x];
            output[y][x] = std::sqrt(vx * vx + vy * vy);
        }
    }
}

// ---------------- Main ----------------

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " input.pgm output.pgm filter\n"
              << "Filters: blur, sharpen, sobelx, sobely, sobelmag\n";
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        printUsage(argv[0]);
        return 1;
    }

    std::string inputFile  = argv[1];
    std::string outputFile = argv[2];
    std::string filterName = argv[3];

    int width = 0, height = 0;
    Image input;

    if (!readPGM(inputFile, input, width, height)) {
        return 1;
    }

    Image output;

    auto t0 = std::chrono::high_resolution_clock::now();

    if (filterName == "blur") {
        convolve2D_omp(input, output, makeBoxBlur3x3());
    } else if (filterName == "sharpen") {
        convolve2D_omp(input, output, makeSharpen3x3());
    } else if (filterName == "sobelx") {
        convolve2D_omp(input, output, makeSobelX());
    } else if (filterName == "sobely") {
        convolve2D_omp(input, output, makeSobelY());
    } else if (filterName == "sobelmag") {
        sobelMagnitude_omp(input, output);
    } else {
        std::cerr << "Unknown filter: " << filterName << "\n";
        printUsage(argv[0]);
        return 1;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!writePGM(outputFile, output, width, height)) {
        return 1;
    }

    std::cout << "OpenMP " << filterName
              << " convolution time: " << ms << " ms\n";
    std::cout << "Wrote output to " << outputFile << "\n";

    return 0;
}