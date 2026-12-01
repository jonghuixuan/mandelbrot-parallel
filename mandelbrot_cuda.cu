#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <cstdlib>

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

    // 1. Allocate Host (CPU) and Device (GPU) memory
    unsigned char* h_image = (unsigned char*)malloc(imgSize);
    unsigned char* d_image = nullptr;
    cudaMalloc((void**)&d_image, imgSize);

    // 2. Configure 2D Thread Block (16x16 = 256 threads) and 2D Grid (75x75 blocks)
    dim3 blockSize(16, 16);
    dim3 gridSize((WIDTH + blockSize.x - 1) / blockSize.x,
                  (HEIGHT + blockSize.y - 1) / blockSize.y);

    // Warm-up run (initializes CUDA context so first-run driver overhead doesn't skew timing)
    mandelbrotKernel<<<gridSize, blockSize>>>(d_image, WIDTH, HEIGHT, MAX_ITER, X_MIN, X_MAX, Y_MIN, Y_MAX);
    cudaDeviceSynchronize();

    std::cout << "Starting CUDA Mandelbrot Computation (" << gridSize.x << "x" << gridSize.y
              << " blocks of " << blockSize.x << "x" << blockSize.y << " threads)..." << std::endl;

    // Create CUDA events for accurate GPU hardware timing
    cudaEvent_t start_total, stop_total, start_kernel, stop_kernel;
    cudaEventCreate(&start_total);
    cudaEventCreate(&stop_total);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&stop_kernel);

    // Start total timer (Kernel + Device-to-Host Memory Copy)
    cudaEventRecord(start_total);

    // Launch kernel and time pure GPU computation
    cudaEventRecord(start_kernel);
    mandelbrotKernel<<<gridSize, blockSize>>>(d_image, WIDTH, HEIGHT, MAX_ITER, X_MIN, X_MAX, Y_MIN, Y_MAX);
    cudaEventRecord(stop_kernel);

    // Copy rendered pixels from GPU VRAM back to CPU RAM
    cudaMemcpy(h_image, d_image, imgSize, cudaMemcpyDeviceToHost);

    cudaEventRecord(stop_total);
    cudaEventSynchronize(stop_total);

    float kernel_ms = 0.0f, total_ms = 0.0f;
    cudaEventElapsedTime(&kernel_ms, start_kernel, stop_kernel);
    cudaEventElapsedTime(&total_ms, start_total, stop_total);

    std::cout << "Computation complete!" << std::endl;
    std::cout << "Kernel-Only Execution Time: " << (kernel_ms / 1000.0) << " seconds (" << kernel_ms << " ms)" << std::endl;
    std::cout << "Total Time (Kernel + Memcpy): " << (total_ms / 1000.0) << " seconds (" << total_ms << " ms)" << std::endl;

    savePPM("mandelbrot_cuda.ppm", h_image);
    std::cout << "Image saved to mandelbrot_cuda.ppm" << std::endl;

    // Clean up events and memory
    cudaEventDestroy(start_total);
    cudaEventDestroy(stop_total);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);
    cudaFree(d_image);
    free(h_image);

    return 0;
}