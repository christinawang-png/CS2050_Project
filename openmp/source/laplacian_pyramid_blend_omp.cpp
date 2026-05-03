// laplacian_pyramid_blend_omp.cpp
// Laplacian pyramid blending of two grayscale images using OpenMP.
//
// Modes:
//   File mode:
//     ./lp_blend_omp imgA.pgm imgB.pgm output.pgm
//
//   Synthetic mode:
//     ./lp_blend_omp synthetic WIDTH HEIGHT output.pgm
//   (synthetic mode generates two synthetic images of given size and
//    skips writing the output file; only timing is printed.)
//
// Compile:
//   g++ -O2 -fopenmp laplacian_pyramid_blend_omp.cpp -o lp_blend_omp

#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cmath>
#include <chrono>
#include <omp.h>

using Image = std::vector<std::vector<float>>;

// ---------------- PGM I/O ----------------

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

// ---------------- Basic ops: convolution, downsample, upsample ----------------

void convolve2D(const Image &input,
                Image &output,
                const std::vector<std::vector<float>> &kernel)
{
    int H = (int)input.size();
    int W = (H > 0) ? (int)input[0].size() : 0;

    int kH = (int)kernel.size();
    int kW = (kH > 0) ? (int)kernel[0].size() : 0;
    int kCy = kH / 2;
    int kCx = kW / 2;

    output.assign(H, std::vector<float>(W, 0.0f));

    #pragma omp parallel
    {
        // ---------- 1) Fast interior region: no bounds checks ----------
        int y0 = kCy;
        int y1 = H - (kH - kCy - 1);
        int x0 = kCx;
        int x1 = W - (kW - kCx - 1);
    
        #pragma omp for schedule(static) nowait
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                float sum = 0.0f;
                // iy, ix guaranteed in-bounds here
                for (int ky = 0; ky < kH; ++ky) {
                    int iy = y + (ky - kCy);
                    const float* in_row = &input[iy][x - kCx];
                    const float* k_row  = &kernel[ky][0];
    
                    #pragma omp simd reduction(+:sum)
                    for (int kx = 0; kx < kW; ++kx) {
                        sum += in_row[kx] * k_row[kx];
                    }
                }
                output[y][x] = sum;
            }
        }
    
        // ---------- 2) Border region: with bounds checks ----------
        #pragma omp for schedule(static)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (y >= y0 && y < y1 && x >= x0 && x < x1)
                    continue;   // interior already done
    
                float sum = 0.0f;
                for (int ky = 0; ky < kH; ++ky) {
                    int iy = y + (ky - kCy);
                    if (iy < 0 || iy >= H) continue;
    
                    for (int kx = 0; kx < kW; ++kx) {
                        int ix = x + (kx - kCx);
                        if (ix < 0 || ix >= W) continue;
    
                        sum += input[iy][ix] * kernel[ky][kx];
                    }
                }
                output[y][x] = sum;
            }
        }
    }
}

// 5x5 Gaussian kernel
std::vector<std::vector<float>> makeGaussian5x5() {
    std::vector<std::vector<float>> k = {
        {1,  4,  6,  4, 1},
        {4, 16, 24, 16, 4},
        {6, 24, 36, 24, 6},
        {4, 16, 24, 16, 4},
        {1,  4,  6,  4, 1}
    };
    float sum = 0.0f;
    for (auto &row : k)
        for (float v : row) sum += v;
    for (auto &row : k)
        for (float &v : row) v /= sum;
    return k;
}

Image downsample2(const Image &input) {
    int inH = (int)input.size();
    int inW = (inH > 0) ? (int)input[0].size() : 0;
    int outH = std::max(1, inH / 2);
    int outW = std::max(1, inW / 2);

    Image out(outH, std::vector<float>(outW, 0.0f));

    for (int y = 0; y < outH; ++y) {
        for (int x = 0; x < outW; ++x) {
            int iy = std::min(2 * y, inH - 1);
            int ix = std::min(2 * x, inW - 1);
            out[y][x] = input[iy][ix];
        }
    }
    return out;
}

Image upsample2(const Image &input, int targetH, int targetW) {
    int inH = (int)input.size();
    int inW = (inH > 0) ? (int)input[0].size() : 0;

    Image out(targetH, std::vector<float>(targetW, 0.0f));

    for (int y = 0; y < targetH; ++y) {
        for (int x = 0; x < targetW; ++x) {
            int iy = std::min(y / 2, inH - 1);
            int ix = std::min(x / 2, inW - 1);
            out[y][x] = input[iy][ix];
        }
    }
    return out;
}

// ---------------- Pyramids ----------------

std::vector<Image> buildGaussianPyramid(const Image &base, int levels) {
    std::vector<Image> G;
    G.reserve(levels);

    auto gauss = makeGaussian5x5();
    Image current = base;
    for (int l = 0; l < levels; ++l) {
        Image blurred;
        convolve2D(current, blurred, gauss);
        G.push_back(blurred);
        if (l < levels - 1) {
            current = downsample2(blurred);
        }
    }
    return G;
}

std::vector<Image> buildLaplacianPyramid(const std::vector<Image> &G) {
    int L = (int)G.size();
    std::vector<Image> Lp(L);

    auto gauss = makeGaussian5x5();

    for (int l = 0; l < L - 1; ++l) {
        int H = (int)G[l].size();
        int W = (H > 0) ? (int)G[l][0].size() : 0;

        Image up = upsample2(G[l+1], H, W);
        Image up_blur;
        convolve2D(up, up_blur, gauss);

        Lp[l].assign(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                Lp[l][y][x] = G[l][y][x] - up_blur[y][x];
            }
        }
    }

    Lp[L-1] = G[L-1];
    return Lp;
}

std::vector<Image> blendLaplacianPyramids(const std::vector<Image> &LA,
                                          const std::vector<Image> &LB,
                                          const std::vector<Image> &GM)
{
    int L = (int)LA.size();
    std::vector<Image> LC(L);

    for (int l = 0; l < L; ++l) {
        int H = (int)LA[l].size();
        int W = (H > 0) ? (int)LA[l][0].size() : 0;
        LC[l].assign(H, std::vector<float>(W, 0.0f));

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float m = GM[l][y][x];
                float a = LA[l][y][x];
                float b = LB[l][y][x];
                LC[l][y][x] = m * a + (1.0f - m) * b;
            }
        }
    }
    return LC;
}

Image reconstructFromLaplacian(const std::vector<Image> &L) {
    int Llevels = (int)L.size();
    if (Llevels == 0) return Image();

    auto gauss = makeGaussian5x5();
    Image recon = L.back();

    for (int l = Llevels - 2; l >= 0; --l) {
        int H = (int)L[l].size();
        int W = (H > 0) ? (int)L[l][0].size() : 0;

        Image up = upsample2(recon, H, W);
        Image up_blur;
        convolve2D(up, up_blur, gauss);

        Image new_recon(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                new_recon[y][x] = up_blur[y][x] + L[l][y][x];
            }
        }
        recon = std::move(new_recon);
    }
    return recon;
}

// ---------------- Mask and synthetic images ----------------

Image makeLeftRightMask(int W, int H) {
    Image M(H, std::vector<float>(W, 0.0f));
    int mid = W / 2;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            M[y][x] = (x < mid) ? 1.0f : 0.0f;
        }
    }
    return M;
}

void makeSyntheticPair(int W, int H, Image &A, Image &B) {
    A.assign(H, std::vector<float>(W, 0.0f));
    B.assign(H, std::vector<float>(W, 0.0f));

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = x - W / 2.0f;
            float dy = y - H / 2.0f;
            float r  = std::sqrt(dx*dx + dy*dy);
            A[y][x] = std::max(0.0f, 255.0f - r);

            B[y][x] = (float)((x + 2*y) % 256);
        }
    }
}

// ---------------- Main ----------------

int main(int argc, char* argv[]) {
    if (!((argc == 4) || (argc == 5 && std::string(argv[1]) == "synthetic"))) {
        std::cerr << "Usage:\n"
                  << "  File mode:      " << argv[0] << " imgA.pgm imgB.pgm output.pgm\n"
                  << "  Synthetic mode: " << argv[0] << " synthetic WIDTH HEIGHT output.pgm\n";
        return 1;
    }

    Image A, B;
    int W = 0, H = 0;
    std::string outFile;

    if (argc == 4) {
        // File mode
        std::string fileA = argv[1];
        std::string fileB = argv[2];
        outFile = argv[3];

        int wA = 0, hA = 0;
        int wB = 0, hB = 0;

        if (!readPGM(fileA, A, wA, hA)) return 1;
        if (!readPGM(fileB, B, wB, hB)) return 1;

        if (wA != wB || hA != hB) {
            std::cerr << "Input images must have same dimensions\n";
            return 1;
        }
        W = wA; H = hA;
    } else {
        // Synthetic mode
        W = std::stoi(argv[2]);
        H = std::stoi(argv[3]);
        outFile = argv[4]; // ignored for writing

        if (W <= 0 || H <= 0) {
            std::cerr << "Invalid synthetic size.\n";
            return 1;
        }
        makeSyntheticPair(W, H, A, B);
    }

    bool syntheticMode = (argc == 5 && std::string(argv[1]) == "synthetic");

    // Determine number of pyramid levels
    int levels = 5;
    {
        int tmpW = W, tmpH = H;
        int maxLevels = 1;
        while (tmpW > 1 && tmpH > 1 && maxLevels < levels) {
            tmpW /= 2; tmpH /= 2; ++maxLevels;
        }
        levels = maxLevels;
    }

    Image M = makeLeftRightMask(W, H);

    auto t0 = std::chrono::high_resolution_clock::now();

    auto GA = buildGaussianPyramid(A, levels);
    auto GB = buildGaussianPyramid(B, levels);
    auto GM = buildGaussianPyramid(M, levels);

    auto LA = buildLaplacianPyramid(GA);
    auto LB = buildLaplacianPyramid(GB);

    auto LC = blendLaplacianPyramids(LA, LB, GM);

    Image blended = reconstructFromLaplacian(LC);

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!syntheticMode) {
        if (!writePGM(outFile, blended, W, H)) return 1;
        std::cout << "Wrote output to " << outFile << "\n";
    }

    std::cout << "OpenMP Laplacian pyramid blend time: " << ms << " ms\n";
    return 0;
}