// image_convolution_mpi.cpp
// MPI 2D image convolution (box blur) with row-wise domain decomposition.
//
// Compile:
//   mpicxx -O2 source/image_convolution_mpi.cpp -o img_conv_mpi
//
// Run (example with 4 ranks):
//   mpirun -np 4 ./img_conv_mpi img.pgm output_blur_mpi.pgm

#include <mpi.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cmath>
#include <chrono>

using std::vector;
using std::string;

// ---------- PGM I/O (used only on rank 0) ----------

bool readPGM(const string &filename, vector<float> &img, int &width, int &height) {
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

    // Skip comments
    char ch;
    in.get(ch);
    while (in.peek() == '#') {
        string comment;
        std::getline(in, comment);
    }

    int maxval;
    in >> width >> height >> maxval;
    in.get(ch); // consume single whitespace

    img.assign(width * height, 0.0f);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            unsigned char v;
            in.read(reinterpret_cast<char*>(&v), 1);
            img[y * width + x] = static_cast<float>(v);
        }
    }
    return true;
}

bool writePGM(const string &filename, const vector<float> &img, int width, int height) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Could not open output file: " << filename << "\n";
        return false;
    }

    out << "P5\n" << width << " " << height << "\n255\n";

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float v = img[y * width + x];
            if (v < 0.0f)   v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            unsigned char b = static_cast<unsigned char>(v);
            out.write(reinterpret_cast<char*>(&b), 1);
        }
    }
    return true;
}

// ---------- 3x3 box blur kernel ----------

vector<float> makeBoxBlur3x3Kernel() {
    float v = 1.0f / 9.0f;
    return {
        v, v, v,
        v, v, v,
        v, v, v
    };
}

// ---------- Local convolution on subdomain with halo rows ----------
// local_in:  (local_rows + 2) x width (row-major), includes 1 halo row top and bottom
// local_out: local_rows x width (row-major), result for interior rows

void convolve_local_blur3x3(const vector<float> &local_in,
                            vector<float> &local_out,
                            int width,
                            int local_rows)
{
    const int halo = 1;
    const int full_rows = local_rows + 2 * halo;

    local_out.assign(local_rows * width, 0.0f);

    // 3x3 kernel indices:
    // (-1,-1) (-1,0) (-1,1)
    // ( 0,-1) ( 0,0) ( 0,1)
    // ( 1,-1) ( 1,0) ( 1,1)
    const float k = 1.0f / 9.0f;

    for (int ly = 0; ly < local_rows; ++ly) {
        int y = ly + halo;  // row index in local_in
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;

            for (int dy = -1; dy <= 1; ++dy) {
                int yy = y + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = x + dx;
                    if (yy >= 0 && yy < full_rows &&
                        xx >= 0 && xx < width) {
                        sum += local_in[yy * width + xx] * k;
                    }
                }
            }

            local_out[ly * width + x] = sum;
        }
    }
}

// ---------- Main MPI program ----------

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (argc < 3) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " input.pgm output.pgm\n";
        }
        MPI_Finalize();
        return 1;
    }

    string inputFile  = argv[1];
    string outputFile = argv[2];

    int width = 0, height = 0;
    vector<float> full_img;

    auto t0_global = std::chrono::high_resolution_clock::now();

    // Rank 0 reads the image
    if (rank == 0) {
        if (!readPGM(inputFile, full_img, width, height)) {
            MPI_Abort(comm, 1);
        }
    }

    // Broadcast width and height to all ranks
    MPI_Bcast(&width,  1, MPI_INT, 0, comm);
    MPI_Bcast(&height, 1, MPI_INT, 0, comm);

    if (width <= 0 || height <= 0) {
        MPI_Finalize();
        return 1;
    }

    // Compute row distribution among ranks
    vector<int> rows_per_rank(size, height / size);
    int remainder = height % size;
    for (int r = 0; r < size; ++r) {
        if (r < remainder) rows_per_rank[r]++;
    }

    vector<int> displs_rows(size, 0);
    for (int r = 1; r < size; ++r) {
        displs_rows[r] = displs_rows[r-1] + rows_per_rank[r-1];
    }

    int local_rows = rows_per_rank[rank];

    // Prepare counts/displs in terms of elements (floats)
    vector<int> sendcounts(size), displs(size);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            sendcounts[r] = rows_per_rank[r] * width;
            displs[r]     = displs_rows[r] * width;
        }
    }

    // Allocate local storage (without halos yet)
    vector<float> local_in_nohalo(local_rows * width, 0.0f);

    // Scatter rows from rank 0 to all ranks
    MPI_Scatterv(rank == 0 ? full_img.data() : nullptr,
                 sendcounts.data(), displs.data(), MPI_FLOAT,
                 local_in_nohalo.data(), local_rows * width, MPI_FLOAT,
                 0, comm);

    // Add halo rows (top and bottom)
    const int halo = 1;
    int full_local_rows = local_rows + 2 * halo;
    vector<float> local_in(full_local_rows * width, 0.0f);

    // Copy interior rows into [1 .. local_rows] of local_in
    for (int ly = 0; ly < local_rows; ++ly) {
        for (int x = 0; x < width; ++x) {
            local_in[(ly + halo) * width + x] = local_in_nohalo[ly * width + x];
        }
    }

    // Exchange halos with neighbors
    MPI_Status status;

    // Send top row of interior to rank-1, receive bottom halo from rank-1
    if (rank > 0) {
        // send first interior row (index halo)
        MPI_Sendrecv(&local_in[halo * width], width, MPI_FLOAT, rank - 1, 0,
                     &local_in[0],            width, MPI_FLOAT, rank - 1, 1,
                     comm, &status);
    }

    // Send bottom row of interior to rank+1, receive top halo from rank+1
    if (rank < size - 1) {
        // last interior row index: halo + local_rows - 1
        int last_idx = (halo + local_rows - 1) * width;
        MPI_Sendrecv(&local_in[last_idx], width, MPI_FLOAT, rank + 1, 1,
                     &local_in[(halo + local_rows) * width], width, MPI_FLOAT,
                     rank + 1, 0, comm, &status);
    }

    // Local convolution
    vector<float> local_out;
    auto t0 = std::chrono::high_resolution_clock::now();
    convolve_local_blur3x3(local_in, local_out, width, local_rows);
    auto t1 = std::chrono::high_resolution_clock::now();
    double local_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Gather results on rank 0
    vector<float> full_out;
    if (rank == 0) {
        full_out.assign(width * height, 0.0f);
    }

    // Prepare recvcounts/displs for gather (same as sendcounts/displs)
    MPI_Gatherv(local_out.data(), local_rows * width, MPI_FLOAT,
                rank == 0 ? full_out.data() : nullptr,
                sendcounts.data(), displs.data(), MPI_FLOAT,
                0, comm);

    auto t1_global = std::chrono::high_resolution_clock::now();
    double global_ms = std::chrono::duration<double, std::milli>(t1_global - t0_global).count();

    if (rank == 0) {
        if (!writePGM(outputFile, full_out, width, height)) {
            MPI_Abort(comm, 1);
        }
        std::cout << "MPI blur convolution time (overall): " << global_ms << " ms\n";
        std::cout << "Wrote output to " << outputFile << "\n";
    }

    // Optionally each rank can print its local compute time
    // std::cout << "Rank " << rank << " local compute time: " << local_ms << " ms\n";

    MPI_Finalize();
    return 0;
}