#include <mpi.h>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <iomanip>
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

// Exact same parameters as sequential & OpenMP baselines
const int WIDTH = 1200;
const int HEIGHT = 1200;
const int MAX_ITER = 1000;

const double X_MIN = -2.0;
const double X_MAX = 1.0;
const double Y_MIN = -1.5;
const double Y_MAX = 1.5;

void computeMandelbrotChunk(unsigned char* local_image, int start_y, int end_y) {
    for (int y = start_y; y < end_y; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            double cr = X_MIN + (x / (double)WIDTH) * (X_MAX - X_MIN);
            double ci = Y_MIN + (y / (double)HEIGHT) * (Y_MAX - Y_MIN);

            double zr = 0.0;
            double zi = 0.0;
            int iter = 0;

            while (zr * zr + zi * zi <= 4.0 && iter < MAX_ITER) {
                double temp = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = temp;
                iter++;
            }

            // Local buffer index starts from row 0 for this process's chunk
            int local_y = y - start_y;
            int pixel_idx = (local_y * WIDTH + x) * 3;

            if (iter == MAX_ITER) {
                local_image[pixel_idx + 0] = 0;
                local_image[pixel_idx + 1] = 0;
                local_image[pixel_idx + 2] = 0;
            } else {
                local_image[pixel_idx + 0] = (iter * 7) % 256;
                local_image[pixel_idx + 1] = (iter * 13) % 256;
                local_image[pixel_idx + 2] = (iter * 21) % 256;
            }
        }
    }
}

void savePPM(const char* filename, const unsigned char* image) {
    std::ofstream file(filename, std::ios::binary);
    file << "P6\n" << WIDTH << " " << HEIGHT << "\n255\n";
    file.write((char*)image, WIDTH * HEIGHT * 3);
    file.close();
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (HEIGHT % size != 0) {
        if (rank == 0) {
            std::cerr << "Error: HEIGHT (" << HEIGHT << ") must be divisible by process count (" << size << ")." << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    int rows_per_proc = HEIGHT / size;
    int start_y = rank * rows_per_proc;
    int end_y = start_y + rows_per_proc;

    size_t local_size = rows_per_proc * WIDTH * 3 * sizeof(unsigned char);
    unsigned char* local_image = (unsigned char*)malloc(local_size);

    size_t full_size = WIDTH * HEIGHT * 3 * sizeof(unsigned char);
    unsigned char* full_image = nullptr;
    if (rank == 0) {
        full_image = (unsigned char*)malloc(full_size);
        std::cout << "Starting MPI Mandelbrot Computation with " << size << " processes..." << std::endl;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    computeMandelbrotChunk(local_image, start_y, end_y);

    int chunk_elements = rows_per_proc * WIDTH * 3;
    MPI_Gather(local_image, chunk_elements, MPI_UNSIGNED_CHAR,
               full_image, chunk_elements, MPI_UNSIGNED_CHAR,
               0, MPI_COMM_WORLD);

    double end = MPI_Wtime();

    // Collect Peak OS Memory across all MPI processes
    PROCESS_MEMORY_COUNTERS pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    unsigned long long local_peak_bytes = pmc.PeakWorkingSetSize;
    unsigned long long total_peak_bytes = 0;
    MPI_Reduce(&local_peak_bytes, &total_peak_bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "Computation complete!" << std::endl;
        std::cout << "Execution Time: " << (end - start) << " seconds" << std::endl;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Per-Process Chunk Buffer: " << (local_size / (1024.0 * 1024.0)) << " MB (" << local_size << " bytes)" << std::endl;
        std::cout << "Rank 0 Full Gather Buffer: " << (full_size / (1024.0 * 1024.0)) << " MB (" << full_size << " bytes)" << std::endl;
        std::cout << "Total Distributed Buffers: " << ((local_size * size + full_size) / (1024.0 * 1024.0)) << " MB" << std::endl;
        std::cout << "Aggregate Peak Process RAM (All " << size << " Ranks): " << (total_peak_bytes / (1024.0 * 1024.0)) << " MB" << std::endl;

        savePPM("mandelbrot_mpi.ppm", full_image);
        std::cout << "Image saved to mandelbrot_mpi.ppm" << std::endl;
        free(full_image);
    }

    free(local_image);
    MPI_Finalize();
    return 0;
}