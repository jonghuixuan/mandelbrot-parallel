#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <iomanip>
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

// Exact same parameters as sequential, OpenMP, and MPI baselines
const int WIDTH = 1200;
const int HEIGHT = 1200;
const int MAX_ITER = 1000;

const double X_MIN = -2.0;
const double X_MAX = 1.0;
const double Y_MIN = -1.5;
const double Y_MAX = 1.5;

// CUDA Kernel: Executed by thousands of GPU threads in parallel (1 thread = 1 pixel)
__global__ void mandelbrotKernel(unsigned char* d_image, int width, int height, int max_iter,
                                 double x_min, double x_max, double y_min, double y_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Boundary check for threads outside the 1200x1200 image
    if (x >= width || y >= height) return;

    double cr = x_min + (x / (double)width) * (x_max - x_min);
    double ci = y_min + (y / (double)height) * (y_max - y_min);

    double zr = 0.0;
    double zi = 0.0;
    int iter = 0;

    while (zr * zr + zi * zi <= 4.0 && iter < max_iter) {
        double temp = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = temp;
        iter++;
    }

    int pixel_idx = (y * width + x) * 3;
    if (iter == max_iter) {
        d_image[pixel_idx + 0] = 0;
        d_image[pixel_idx + 1] = 0;
        d_image[pixel_idx + 2] = 0;
    } else {
        d_image[pixel_idx + 0] = (iter * 7) % 256;
        d_image[pixel_idx + 1] = (iter * 13) % 256;
        d_image[pixel_idx + 2] = (iter * 21) % 256;
    }
}

void savePPM(const char* filename, const unsigned char* image) {
    std::ofstream file(filename, std::ios::binary);
    file << "P6\n" << WIDTH << " " << HEIGHT << "\n255\n";
    file.write((char*)image, WIDTH * HEIGHT * 3);
    file.close();
}

int main() {
    size_t imgSize = WIDTH * HEIGHT * 3 * sizeof(unsigned char);

    unsigned char* h_image = (unsigned char*)malloc(imgSize);
    unsigned char* d_image = nullptr;
    cudaMalloc((void**)&d_image, imgSize);

    // Query GPU VRAM usage after allocation
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    size_t used_vram = total_vram - free_vram;

    dim3 blockSize(16, 16);
    dim3 gridSize((WIDTH + blockSize.x - 1) / blockSize.x,
                  (HEIGHT + blockSize.y - 1) / blockSize.y);

    mandelbrotKernel<<<gridSize, blockSize>>>(d_image, WIDTH, HEIGHT, MAX_ITER, X_MIN, X_MAX, Y_MIN, Y_MAX);
    cudaDeviceSynchronize();

    std::cout << "Starting CUDA Mandelbrot Computation (" << gridSize.x << "x" << gridSize.y
              << " blocks of " << blockSize.x << "x" << blockSize.y << " threads)..." << std::endl;

    cudaEvent_t start_total, stop_total, start_kernel, stop_kernel;
    cudaEventCreate(&start_total);
    cudaEventCreate(&stop_total);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&stop_kernel);

    cudaEventRecord(start_total);
    cudaEventRecord(start_kernel);
    mandelbrotKernel<<<gridSize, blockSize>>>(d_image, WIDTH, HEIGHT, MAX_ITER, X_MIN, X_MAX, Y_MIN, Y_MAX);
    cudaEventRecord(stop_kernel);

    cudaMemcpy(h_image, d_image, imgSize, cudaMemcpyDeviceToHost);

    cudaEventRecord(stop_total);
    cudaEventSynchronize(stop_total);

    float kernel_ms = 0.0f, total_ms = 0.0f;
    cudaEventElapsedTime(&kernel_ms, start_kernel, stop_kernel);
    cudaEventElapsedTime(&total_ms, start_total, stop_total);

    std::cout << "Computation complete!" << std::endl;
    std::cout << "Kernel-Only Execution Time: " << (kernel_ms / 1000.0) << " seconds (" << kernel_ms << " ms)" << std::endl;
    std::cout << "Total Time (Kernel + Memcpy): " << (total_ms / 1000.0) << " seconds (" << total_ms << " ms)" << std::endl;

    // Memory Usage Reporting (Host RAM + Device VRAM)
    PROCESS_MEMORY_COUNTERS pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Host (CPU) Image Buffer: " << (imgSize / (1024.0 * 1024.0)) << " MB (" << imgSize << " bytes)" << std::endl;
    std::cout << "Device (GPU) VRAM Buffer: " << (imgSize / (1024.0 * 1024.0)) << " MB (" << imgSize << " bytes)" << std::endl;
    std::cout << "Total PCIe Transfer (D2H): " << (imgSize / (1024.0 * 1024.0)) << " MB" << std::endl;
    std::cout << "Host Peak RAM Usage: " << (pmc.PeakWorkingSetSize / (1024.0 * 1024.0)) << " MB" << std::endl;
    std::cout << "GPU VRAM Used / Total: " << (used_vram / (1024.0 * 1024.0)) << " MB / "
              << (total_vram / (1024.0 * 1024.0)) << " MB" << std::endl;

    savePPM("mandelbrot_cuda.ppm", h_image);
    std::cout << "Image saved to mandelbrot_cuda.ppm" << std::endl;

    cudaEventDestroy(start_total);
    cudaEventDestroy(stop_total);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);
    cudaFree(d_image);
    free(h_image);

    return 0;
}