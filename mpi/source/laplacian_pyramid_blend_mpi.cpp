// laplacian_pyramid_blend_mpi.cpp
// MPI-assisted Laplacian pyramid blending of two grayscale images.
//
// Rank 0 holds the full images and runs the pyramid logic.
// Gaussian blurs are done in parallel via mpi_gaussian_blur (row-wise decomposition).
//
// Modes:
//   File mode:
//     mpirun -np P ./lp_blend_mpi imgA.pgm imgB.pgm output.pgm
//
//   Synthetic mode (no output write, just timing):
//     mpirun -np P ./lp_blend_mpi synthetic WIDTH HEIGHT output_ignored.pgm
//
// Compile:
//   mpicxx -O2 -std=c++17 laplacian_pyramid_blend_mpi.cpp -o lp_blend_mpi

#include <mpi.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cmath>
#include <chrono>

using Image = std::vector<std::vector<float>>;
using std::vector;
using std::string;

// ---------------- PGM I/O (rank 0 only) ----------------

bool readPGM(const string &filename, Image &img, int &width, int &height) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        std::cerr << "Could not open input file: " << filename << "\n";
        return false;
    }
    string magic;
    in >> magic;
    if (magic != "P5") {
        std::cerr << "Unsupported PGM format (need P5)\n";
        return false;
    }

    char ch;
    in.get(ch);
    while (in.peek() == '#') {
        string comment;
        std::getline(in, comment);
    }

    int maxval;
    in >> width >> height >> maxval;
    in.get(ch); // consume whitespace

    img.assign(height, std::vector<float>(width, 0.0f));
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            unsigned char v;
            in.read(reinterpret_cast<char*>(&v), 1);
            img[y][x] = static_cast<float>(v);
        }
    return true;
}

bool writePGM(const string &filename, const Image &img, int width, int height) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Could not open output file: " << filename << "\n";
        return false;
    }
    out << "P5\n" << width << " " << height << "\n255\n";
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            float v = img[y][x];
            if (v < 0.0f)   v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            unsigned char b = static_cast<unsigned char>(v);
            out.write(reinterpret_cast<char*>(&b), 1);
        }
    return true;
}

// ---------------- 5x5 Gaussian kernel ----------------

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

// Flatten/unflatten helpers for rank 0

void flatten(const Image &img, vector<float> &buf, int &width, int &height) {
    height = (int)img.size();
    width  = height ? (int)img[0].size() : 0;
    buf.assign(width * height, 0.0f);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            buf[y * width + x] = img[y][x];
}

void unflatten(const vector<float> &buf, Image &img, int width, int height) {
    img.assign(height, std::vector<float>(width, 0.0f));
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            img[y][x] = buf[y * width + x];
}

// ---------------- Synthetic data (rank 0 only) ----------------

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

// ---------------- Mask (rank 0 only) ----------------

Image makeLeftRightMask(int W, int H) {
    Image M(H, std::vector<float>(W, 0.0f));
    int mid = W / 2;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            M[y][x] = (x < mid) ? 1.0f : 0.0f;
    return M;
}

// ---------------- MPI Gaussian blur on full image ----------------
//
// Rank 0 provides 'in' and gets 'out'; all ranks participate in the parallel
// convolution via row-wise domain decomposition with 2-row halos.

void mpi_gaussian_blur(const Image &in, Image &out, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int width = 0, height = 0;
    vector<float> full_in;

    if (rank == 0) {
        flatten(in, full_in, width, height);
    }

    // Broadcast dimensions
    MPI_Bcast(&width,  1, MPI_INT, 0, comm);
    MPI_Bcast(&height, 1, MPI_INT, 0, comm);

    if (width <= 0 || height <= 0) {
        return;
    }

    // Row distribution
    vector<int> rows_per_rank(size, height / size);
    int rem = height % size;
    for (int r = 0; r < size; ++r)
        if (r < rem) rows_per_rank[r]++;

    vector<int> displs_rows(size, 0);
    for (int r = 1; r < size; ++r)
        displs_rows[r] = displs_rows[r-1] + rows_per_rank[r-1];

    int local_rows = rows_per_rank[rank];

    vector<int> sendcounts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        sendcounts[r] = rows_per_rank[r] * width;
        displs[r]     = displs_rows[r] * width;
    }

    vector<float> local_in_nohalo(local_rows * width, 0.0f);
    MPI_Scatterv(rank == 0 ? full_in.data() : nullptr,
                 sendcounts.data(), displs.data(), MPI_FLOAT,
                 local_in_nohalo.data(), local_rows * width, MPI_FLOAT,
                 0, comm);

    // Add halos (2 rows top and bottom)
    const int halo = 2;
    int full_local_rows = local_rows + 2 * halo;
    vector<float> local_in(full_local_rows * width, 0.0f);

    for (int ly = 0; ly < local_rows; ++ly)
        for (int x = 0; x < width; ++x)
            local_in[(ly + halo) * width + x] = local_in_nohalo[ly * width + x];

// ---------------- Non-blocking halo exchange + overlapped convolution ----------------

    // Local 5x5 Gaussian convolution setup
    const int kH = 5, kW = 5;
    const int kCy = 2, kCx = 2;
    std::vector<float> kernel_flat;
    {
        auto k2d = makeGaussian5x5();
        kernel_flat.assign(kH * kW, 0.0f);
        int idx = 0;
        for (int i = 0; i < kH; ++i)
            for (int j = 0; j < kW; ++j)
                kernel_flat[idx++] = k2d[i][j];
    }

    std::vector<float> local_out(local_rows * width, 0.0f);

    // Post non-blocking halo exchanges.
    MPI_Request reqs[4];
    int nreq = 0;

    // Neighbor above: exchange top 2 interior rows <-> its bottom 2
    if (rank > 0) {
        // receive top halo
        MPI_Irecv(&local_in[0], 2 * width, MPI_FLOAT,
                  rank - 1, 10, comm, &reqs[nreq++]);
        // send our top 2 interior rows
        MPI_Isend(&local_in[halo * width], 2 * width, MPI_FLOAT,
                  rank - 1, 11, comm, &reqs[nreq++]);
    }

    // Neighbor below: exchange bottom 2 interior rows <-> its top 2
    if (rank < size - 1) {
        // receive bottom halo
        MPI_Irecv(&local_in[(halo + local_rows) * width], 2 * width, MPI_FLOAT,
                  rank + 1, 11, comm, &reqs[nreq++]);
        // send our bottom 2 interior rows
        int last_int_start = (halo + local_rows - 2) * width;
        MPI_Isend(&local_in[last_int_start], 2 * width, MPI_FLOAT,
                  rank + 1, 10, comm, &reqs[nreq++]);
    }

    // Helper lambda: blur a single local row index ly (0..local_rows-1)
    auto blur_row = [&](int ly) {
        int y = ly + halo;  // index into local_in with halos
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = 0; ky < kH; ++ky) {
                int yy = y + (ky - kCy);
                if (yy < 0 || yy >= full_local_rows) continue;
                for (int kx = 0; kx < kW; ++kx) {
                    int xx = x + (kx - kCx);
                    if (xx < 0 || xx >= width) continue;
                    float w = kernel_flat[ky * kW + kx];
                    sum += local_in[yy * width + xx] * w;
                }
            }
            local_out[ly * width + x] = sum;
        }
    };

    // Overlap: blur interior rows that do NOT need halo data while halos are in flight.
    // With radius=2, rows ly=2..local_rows-3 are safe (if they exist).
    int inner_start = (local_rows > 4) ? 2 : local_rows;           // if <=4 rows, no "deep interior"
    int inner_end   = (local_rows > 4) ? (local_rows - 2) : inner_start;

    for (int ly = inner_start; ly < inner_end; ++ly) {
        blur_row(ly);
    }

    // Wait for halo exchange to complete before using halo rows.
    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }

    // Now blur the boundary rows that depend on halos (and any rows not done above).
    for (int ly = 0; ly < local_rows; ++ly) {
        if (ly >= inner_start && ly < inner_end) continue;  // already done
        blur_row(ly);
    }

    // ---------------- Gather (unchanged) ----------------
    vector<float> full_out;
    if (rank == 0) {
        full_out.assign(width * height, 0.0f);
    }

    MPI_Gatherv(local_out.data(), local_rows * width, MPI_FLOAT,
                rank == 0 ? full_out.data() : nullptr,
                sendcounts.data(), displs.data(), MPI_FLOAT,
                0, comm);

    if (rank == 0) {
        unflatten(full_out, out, width, height);
    }
}

// ---------------- Serial-only helpers on rank 0 ----------------

Image downsample2(const Image &input) {
    int H = (int)input.size();
    int W = H ? (int)input[0].size() : 0;
    int outH = std::max(1, H / 2);
    int outW = std::max(1, W / 2);
    Image out(outH, std::vector<float>(outW, 0.0f));
    for (int y = 0; y < outH; ++y)
        for (int x = 0; x < outW; ++x) {
            int iy = std::min(2*y, H - 1);
            int ix = std::min(2*x, W - 1);
            out[y][x] = input[iy][ix];
        }
    return out;
}

Image upsample2(const Image &input, int targetH, int targetW) {
    int inH = (int)input.size();
    int inW = inH ? (int)input[0].size() : 0;
    Image out(targetH, std::vector<float>(targetW, 0.0f));
    for (int y = 0; y < targetH; ++y)
        for (int x = 0; x < targetW; ++x) {
            int iy = std::min(y/2, inH - 1);
            int ix = std::min(x/2, inW - 1);
            out[y][x] = input[iy][ix];
        }
    return out;
}

// Gaussian blur on rank 0 using mpi_gaussian_blur internally
Image blur_with_mpi(const Image &in, MPI_Comm comm) {
    Image out;
    mpi_gaussian_blur(in, out, comm);
    return out;
}

// Build Gaussian pyramid on rank 0, blurring via MPI
std::vector<Image> buildGaussianPyramid_MPI(const Image &base, int levels,
                                            MPI_Comm comm) {
    std::vector<Image> G;
    G.reserve(levels);
    Image current = base;
    for (int l = 0; l < levels; ++l) {
        Image blurred = blur_with_mpi(current, comm);
        G.push_back(blurred);
        if (l < levels - 1) {
            current = downsample2(blurred);
        }
    }
    return G;
}

// Laplacian pyramid & blend & reconstruct on rank 0

std::vector<Image> buildLaplacianPyramid(const std::vector<Image> &G) {
    int L = (int)G.size();
    std::vector<Image> Lp(L);
    auto gauss = makeGaussian5x5();

    for (int l = 0; l < L - 1; ++l) {
        int H = (int)G[l].size();
        int W = H ? (int)G[l][0].size() : 0;
        Image up = upsample2(G[l+1], H, W);

        // simple serial blur here
        Image up_blur;
        int kH = (int)gauss.size();
        int kW = kH ? (int)gauss[0].size() : 0;
        int kCy = kH / 2, kCx = kW / 2;

        up_blur.assign(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float sum = 0.0f;
                for (int ky = 0; ky < kH; ++ky)
                    for (int kx = 0; kx < kW; ++kx) {
                        int iy = y + (ky - kCy);
                        int ix = x + (kx - kCx);
                        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                            sum += up[iy][ix] * gauss[ky][kx];
                    }
                up_blur[y][x] = sum;
            }

        Lp[l].assign(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                Lp[l][y][x] = G[l][y][x] - up_blur[y][x];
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
        int W = H ? (int)LA[l][0].size() : 0;
        LC[l].assign(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float m = GM[l][y][x];
                float a = LA[l][y][x];
                float b = LB[l][y][x];
                LC[l][y][x] = m*a + (1.0f - m)*b;
            }
    }
    return LC;
}

Image reconstructFromLaplacian(const std::vector<Image> &L) {
    int Llevels = (int)L.size();
    if (Llevels == 0) return Image();
    auto gauss = makeGaussian5x5();
    int kH = (int)gauss.size();
    int kW = kH ? (int)gauss[0].size() : 0;
    int kCy = kH / 2, kCx = kW / 2;

    Image recon = L.back();
    for (int l = Llevels - 2; l >= 0; --l) {
        int H = (int)L[l].size();
        int W = H ? (int)L[l][0].size() : 0;
        Image up = upsample2(recon, H, W);

        Image up_blur(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float sum = 0.0f;
                for (int ky = 0; ky < kH; ++ky)
                    for (int kx = 0; kx < kW; ++kx) {
                        int iy = y + (ky - kCy);
                        int ix = x + (kx - kCx);
                        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                            sum += up[iy][ix] * gauss[ky][kx];
                    }
                up_blur[y][x] = sum;
            }

        Image new_recon(H, std::vector<float>(W, 0.0f));
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                new_recon[y][x] = up_blur[y][x] + L[l][y][x];
        recon = std::move(new_recon);
    }
    return recon;
}

// ---------------- MPI-assisted Laplacian pyramid blend on rank 0 ----------------

void mpi_laplacian_blend(const Image &A, const Image &B, Image &out,
                         MPI_Comm comm, int levels) {
    int W = (int)A[0].size();
    int H = (int)A.size();

    Image M = makeLeftRightMask(W, H);

    auto GA = buildGaussianPyramid_MPI(A, levels, comm);
    auto GB = buildGaussianPyramid_MPI(B, levels, comm);
    auto GM = buildGaussianPyramid_MPI(M, levels, comm);

    auto LA = buildLaplacianPyramid(GA);
    auto LB = buildLaplacianPyramid(GB);
    auto LC = blendLaplacianPyramids(LA, LB, GM);

    out = reconstructFromLaplacian(LC);
}

// Worker: non-root ranks just drive mpi_gaussian_blur the same number of times
void mpi_laplacian_blend_worker(int W, int H, int levels, MPI_Comm comm) {
    Image dummy(H, std::vector<float>(W, 0.0f));
    Image dummyOut;

    // Rank 0 calls mpi_gaussian_blur 3 * levels times (A, B, M)
    for (int i = 0; i < 3 * levels; ++i) {
        mpi_gaussian_blur(dummy, dummyOut, comm);
    }
}

// ---------------- Main ----------------

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (!((argc == 4) || (argc == 5 && std::string(argv[1]) == "synthetic"))) {
        if (rank == 0) {
            std::cerr << "Usage:\n"
                      << "  File mode:      " << argv[0] << " imgA.pgm imgB.pgm output.pgm\n"
                      << "  Synthetic mode: " << argv[0] << " synthetic WIDTH HEIGHT output.pgm\n";
        }
        MPI_Finalize();
        return 1;
    }

    Image A, B;
    int W = 0, H = 0;
    std::string outFile;
    bool syntheticMode = (argc == 5 && std::string(argv[1]) == "synthetic");

    if (rank == 0) {
        if (!syntheticMode) {
            std::string fileA = argv[1];
            std::string fileB = argv[2];
            outFile = argv[3];

            int wA = 0, hA = 0, wB = 0, hB = 0;
            if (!readPGM(fileA, A, wA, hA)) {
                MPI_Abort(comm, 1);
            }
            if (!readPGM(fileB, B, wB, hB)) {
                MPI_Abort(comm, 1);
            }
            if (wA != wB || hA != hB) {
                std::cerr << "Input images must have same dimensions\n";
                MPI_Abort(comm, 1);
            }
            W = wA; H = hA;
        } else {
            W = std::stoi(argv[2]);
            H = std::stoi(argv[3]);
            outFile = argv[4]; // ignored for synthetic
            if (W <= 0 || H <= 0) {
                std::cerr << "Invalid synthetic size.\n";
                MPI_Abort(comm, 1);
            }
            makeSyntheticPair(W, H, A, B);
        }
    }

    // Broadcast dimensions so other ranks know image size
    MPI_Bcast(&W, 1, MPI_INT, 0, comm);
    MPI_Bcast(&H, 1, MPI_INT, 0, comm);

    // Compute number of pyramid levels
    int levels = 5;
    {
        int tmpW = W, tmpH = H, maxL = 1;
        while (tmpW > 1 && tmpH > 1 && maxL < levels) {
            tmpW /= 2; tmpH /= 2; ++maxL;
        }
        levels = maxL;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    Image blended;
    if (rank == 0) {
        mpi_laplacian_blend(A, B, blended, comm, levels);
    } else {
        mpi_laplacian_blend_worker(W, H, levels, comm);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (rank == 0) {
        if (!syntheticMode) {
            if (!writePGM(outFile, blended, W, H)) {
                MPI_Abort(comm, 1);
            }
            std::cout << "Wrote blended image to " << outFile << "\n";
        }
        std::cout << "MPI Laplacian pyramid blend time: " << ms << " ms\n";
    }

    MPI_Finalize();
    return 0;
}