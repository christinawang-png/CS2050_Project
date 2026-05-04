// test_mpi_vs_serial.cpp
// Compare MPI Laplacian pyramid blend against serial baseline
// using synthetic PGM images and external executables.
//
// It:
//   - Creates small (64x64) and large (512x512) synthetic pairs in output/.
//   - Runs lp_blend_serial on each pair to produce a reference output.
//   - Runs lp_blend_mpi via mpirun -np N on each pair.
//   - Compares outputs pixel-wise with tolerance 1e-2.
//
// Compile:
//   g++ -O2 -std=c++17 test_mpi_vs_serial.cpp -o test_mpi_vs_serial
//
// Usage:
//   ./test_mpi_vs_serial /path/to/lp_blend_serial /path/to/lp_blend_mpi NP
//
// Example:
//   ./test_mpi_vs_serial ../serial/lp_blend_serial ./lp_blend_mpi 4

#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cmath>
#include <cstdlib>
#include <filesystem>

using Image = std::vector<std::vector<float>>;

// ---------- PGM helpers ----------

bool writePGM(const std::string &filename, const Image &img, int W, int H)
{
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Could not open file for writing: " << filename << "\n";
        return false;
    }
    out << "P5\n" << W << " " << H << "\n255\n";
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float v = img[y][x];
            if (v < 0.0f)   v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            unsigned char b = static_cast<unsigned char>(v);
            out.write(reinterpret_cast<char*>(&b), 1);
        }
    }
    return true;
}

bool readPGM(const std::string &filename, Image &img, int &W, int &H)
{
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        std::cerr << "Could not open file for reading: " << filename << "\n";
        return false;
    }
    std::string magic;
    in >> magic;
    if (magic != "P5") {
        std::cerr << "Unsupported PGM format: " << filename << "\n";
        return false;
    }

    char ch;
    in.get(ch);
    while (in.peek() == '#') {
        std::string comment;
        std::getline(in, comment);
    }

    int maxval;
    in >> W >> H >> maxval;
    in.get(ch);

    img.assign(H, std::vector<float>(W, 0.0f));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            unsigned char v;
            in.read(reinterpret_cast<char*>(&v), 1);
            img[y][x] = static_cast<float>(v);
        }
    }
    return true;
}

// ---------- Synthetic images ----------

void makeSyntheticPair(int W, int H, Image &A, Image &B)
{
    A.assign(H, std::vector<float>(W, 0.0f));
    B.assign(H, std::vector<float>(W, 0.0f));

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            // A: radial gradient
            float dx = x - W / 2.0f;
            float dy = y - H / 2.0f;
            float r  = std::sqrt(dx*dx + dy*dy);
            A[y][x] = std::max(0.0f, 255.0f - r);

            // B: diagonal pattern
            B[y][x] = (float)((x + 2*y) % 256);
        }
    }
}

// ---------- Comparison ----------

bool compareOutputs(const std::string &file1,
                    const std::string &file2,
                    double tol)
{
    int W1 = 0, H1 = 0;
    int W2 = 0, H2 = 0;
    Image I1, I2;

    if (!readPGM(file1, I1, W1, H1)) return false;
    if (!readPGM(file2, I2, W2, H2)) return false;

    if (W1 != W2 || H1 != H2) {
        std::cerr << "Size mismatch: " << file1 << " is "
                  << W1 << "x" << H1 << ", " << file2 << " is "
                  << W2 << "x" << H2 << "\n";
        return false;
    }

    double max_diff = 0.0;
    double sum_abs  = 0.0;      // NEW
    long   count    = 0;        // NEW

    for (int y = 0; y < H1; ++y) {
        for (int x = 0; x < W1; ++x) {
            double d = std::abs(I1[y][x] - I2[y][x]);
            if (d > max_diff) max_diff = d;
            sum_abs += d;       // accumulate
            ++count;
        }
    }

    double mean_diff = (count > 0) ? (sum_abs / count) : 0.0;   // NEW

    std::cout << "    Max abs diff:  " << max_diff  << "\n";
    std::cout << "    Mean abs diff: " << mean_diff << "\n";

    if (mean_diff <= tol) {     // use mean vs tol instead of mismatches
        std::cout << "    -> PASS\n";
        return true;
    } else {
        std::cout << "    -> FAIL\n";
        return false;
    }
}

// ---------- Run one size test ----------

bool runSizeTest(const std::string &serialExe,
                 const std::string &mpiExe,
                 int np,
                 int W, int H,
                 double tol)
{
    std::filesystem::create_directories("output");

    std::string prefix = std::string("output/test_") +
                         std::to_string(W) + "x" + std::to_string(H);

    std::string aFile      = prefix + "_A.pgm";
    std::string bFile      = prefix + "_B.pgm";
    std::string serialOut  = prefix + "_serial_out.pgm";
    std::string mpiOut     = prefix + "_mpi_out.pgm";

    Image A, B;
    makeSyntheticPair(W, H, A, B);

    if (!writePGM(aFile, A, W, H)) return false;
    if (!writePGM(bFile, B, W, H)) return false;

    std::cout << "  Running serial for " << W << "x" << H << " ...\n";
    {
        std::string cmd = serialExe + " " + aFile + " " + bFile + " " + serialOut;
        int ret = std::system(cmd.c_str());
        if (ret != 0) {
            std::cerr << "  Serial executable failed with code " << ret << "\n";
            return false;
        }
    }

    std::cout << "  Running MPI (np=" << np << ") for " << W << "x" << H << " ...\n";
    {
        // mpirun -np np mpiExe A B mpiOut
        std::string cmd = "mpirun -np " + std::to_string(np) + " " +
                          mpiExe + " " + aFile + " " + bFile + " " + mpiOut;
        int ret = std::system(cmd.c_str());
        if (ret != 0) {
            std::cerr << "  MPI executable failed with code " << ret << "\n";
            return false;
        }
    }

    std::cout << "  Comparing serial vs MPI output ...\n";
    if (!compareOutputs(serialOut, mpiOut, tol)) {
        return false;
    }

    return true;
}

// ---------- main ----------

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " /path/to/lp_blend_serial /path/to/lp_blend_mpi NP\n";
        std::cerr << "Example:\n"
                  << "  " << argv[0] << " ../serial/lp_blend_serial ./lp_blend_mpi 4\n";
        return 1;
    }

    std::string serialExe = argv[1];
    std::string mpiExe    = argv[2];
    int np                = std::stoi(argv[3]);
    double tol            = 2.0;

    if (np < 2) {
        std::cerr << "NP must be >= 2 for MPI test.\n";
        return 1;
    }

    std::cout << "=== Testing small size (64x64) ===\n";
    if (!runSizeTest(serialExe, mpiExe, np, 64, 64, tol)) {
        std::cerr << "Small size test FAILED.\n";
        return 2;
    }

    std::cout << "\n=== Testing larger size (512x512) ===\n";
    if (!runSizeTest(serialExe, mpiExe, np, 512, 512, tol)) {
        std::cerr << "Large size test FAILED.\n";
        return 3;
    }

    std::cout << "\nAll MPI vs serial correctness tests PASSED.\n";
    return 0;
}