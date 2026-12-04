#include <omp.h>
#include <iostream>
#include <fstream>
#include <chrono>
#include <string>
#include <iomanip>
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

// Adjustable dimensions and precision
const int WIDTH = 1200;
const int HEIGHT = 1200;
const int MAX_ITER = 1000;

// Coordinate boundaries in complex plane
const double X_MIN = -2.0;
const double X_MAX = 1.0;
const double Y_MIN = -1.5;
const double Y_MAX = 1.5;

void computeMandelbrot(unsigned char* image) {
    #pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < HEIGHT; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            // Step 1: Map pixel (x, y) to complex coordinates (cr, ci)
            double cr = X_MIN + (x / (double)WIDTH) * (X_MAX - X_MIN);
            double ci = Y_MIN + (y / (double)HEIGHT) * (Y_MAX - Y_MIN);

            double zr = 0.0;
            double zi = 0.0;
            int iter = 0;

            // Step 2: Escape time algorithm loop
            while (zr * zr + zi * zi <= 4.0 && iter < MAX_ITER) {
                double temp = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = temp;
                iter++;
            }

            // Step 3: Color calculation (RGB)
            int pixel_idx = (y * WIDTH + x) * 3;
            if (iter == MAX_ITER) {
                image[pixel_idx + 0] = 0;   // Red
                image[pixel_idx + 1] = 0;   // Green
                image[pixel_idx + 2] = 0;   // Blue
            } else {
                image[pixel_idx + 0] = (iter * 7) % 256;   // Red
                image[pixel_idx + 1] = (iter * 13) % 256;  // Green
                image[pixel_idx + 2] = (iter * 21) % 256;  // Blue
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
    int num_threads = (argc > 1) ? std::stoi(argv[1]) : omp_get_max_threads();
    omp_set_num_threads(num_threads);

    size_t imgSize = WIDTH * HEIGHT * 3 * sizeof(unsigned char);
    unsigned char* image = (unsigned char*)malloc(imgSize);

    std::cout << "Starting OpenMP Mandelbrot Computation with " << num_threads << " threads..." << std::endl;
    
    double start = omp_get_wtime();
    computeMandelbrot(image);
    double end = omp_get_wtime();
    
    std::cout << "Computation complete!" << std::endl;
    std::cout << "Execution Time: " << (end - start) << " seconds" << std::endl;

    // Memory Usage Reporting
    PROCESS_MEMORY_COUNTERS pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Shared Image Buffer: " << (imgSize / (1024.0 * 1024.0)) << " MB (" << imgSize << " bytes)" << std::endl;
    std::cout << "Peak Process RAM Usage: " << (pmc.PeakWorkingSetSize / (1024.0 * 1024.0)) << " MB" << std::endl;

    savePPM("mandelbrot_omp.ppm", image);
    std::cout << "Image saved to mandelbrot_omp.ppm" << std::endl;

    free(image);
    return 0;
}