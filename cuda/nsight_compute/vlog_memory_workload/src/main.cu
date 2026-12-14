/*
* SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
* SPDX-License-Identifier: MIT
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/


#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_helper.cuh"
#include "lodepng.h"

// Reduced to the ALIGNED optimization level only:
// the UNALIGNED / MULTIPLE_LOADS / WIDE_LOADS kernels were removed.
__constant__ __device__ float rgb_coeff[4] = {0.2126f, 0.7152f, 0.0722f, 0.0f};

__global__ void rgba2grayscale(const uint8_t *__restrict__ input,
                               uint8_t *__restrict__ output, unsigned h, unsigned w,
                               unsigned in_pitch, unsigned out_pitch) {
    const unsigned idx_y = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx_y < h && idx_x < w) {
        constexpr int channel = 4;
        unsigned idx = idx_y * in_pitch + idx_x * channel;
        float gray = rgb_coeff[0] * input[idx] + rgb_coeff[1] * input[idx + 1] +
                     rgb_coeff[2] * input[idx + 2] + rgb_coeff[3] * input[idx + 3];
        output[idx_y * out_pitch + idx_x] = static_cast<uint8_t>(gray);
    }
}

int main(int argc, char **argv) {
    std::string filename = "./images/input.png";
    // load png
    unsigned h, w;
    constexpr unsigned channel = 4;
    std::vector<uint8_t> image;
    unsigned error =
            lodepng::decode(image, w, h, filename, LodePNGColorType::LCT_RGBA);
    if (error) {
        std::cout << "[lodepng] decoder error " << error << ": "
                  << lodepng_error_text(error) << std::endl;
        return -1;
    }

    unsigned pitch_device_rgb =
            divUp(w * channel, CUDA_ALIGNMENT) * CUDA_ALIGNMENT;
    unsigned pitch_device_gray = divUp(w, CUDA_ALIGNMENT) * CUDA_ALIGNMENT;
    uint8_t *input_device, *output_device;
    // prepare cuda buffers
    CudaCheck(
            cudaMalloc(&input_device, h * pitch_device_rgb)) // 3840*2160*4 ~ 32MB
    CudaCheck(cudaMemcpy2D(input_device, pitch_device_rgb, image.data(),
                           w * channel, w * channel, h, cudaMemcpyHostToDevice))
    CudaCheck(
            cudaMalloc(&output_device, h * pitch_device_gray)) // 3840*2160*1 ~ 8MB

    cudaEvent_t start, stop;
    cudaStream_t stream;
    size_t shm = 0; // required shared memory
    CudaCheck(cudaEventCreate(&start))
    CudaCheck(cudaStreamCreate(&stream))
    CudaCheck(cudaEventCreate(&stop))
    // execute the aligned kernel (the only optimization level kept)

    // one block per row-chunk, one thread per pixel
    auto launch_aligned = [&]() {
        dim3 block(256);
        dim3 grid(divUp(w, block.x), divUp(h, block.y));
        rgba2grayscale<<<grid, block, shm, stream>>>(
                input_device, output_device, h, w, pitch_device_rgb,
                pitch_device_gray);
    };

#ifdef BENCHMARK
    constexpr int number_of_warmup_iterations = 10;
    constexpr int number_of_benchmark_iteraions = 100;

    // warmup runs, not timed
    for (int i = 0; i < number_of_warmup_iterations; ++i)
        launch_aligned();
#endif

    CudaCheck(cudaEventRecord(start, stream))
#ifdef BENCHMARK
    for (int i = 0; i < number_of_benchmark_iteraions; ++i)
        launch_aligned();
#else
    launch_aligned();
#endif

    CudaCheck(cudaEventRecord(stop, stream))
    CudaCheck(cudaEventSynchronize(stop))
    CudaCheckError();
    float elapsedTime;
    CudaCheck(cudaEventElapsedTime(&elapsedTime, start, stop))

    // This timing is relatively unreliable if we only run the kernel once
    // in Nsight compute we will get stable timing as it records the kernel and
    // reruns it to sample another alternative is to use the benchmark executable
    printf("Elapsed time for optimization level ALIGNED: %f ms\n", elapsedTime);

    // download cuda buffers
    std::vector<uint8_t> out_image;
    out_image.resize(h * w);
    CudaCheck(cudaMemcpy2D(out_image.data(), w, output_device, pitch_device_gray,
                           w, h, cudaMemcpyDeviceToHost))

    // Encode the image
    error = lodepng::encode("./output.png", out_image, w, h,
                            LodePNGColorType::LCT_GREY);
    if (error)
        std::cout << "encoder error " << error << ": " << lodepng_error_text(error)
                  << std::endl;
    return 0;
}
