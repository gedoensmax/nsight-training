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

#include <cuda_runtime.h>

#include "cuda_helper.cuh"
#include "lodepng.h"
#include "cuda_tile.h"

// CUDA 13.5 Tile IR version of the aligned kernel: same RGBA -> grayscale
// conversion, expressed as a __tile_global__ kernel using cuda::tiles.
// Tile size: one tile per block covers TILE_H rows and TILE_W pixels.
constexpr unsigned channel = 4;
constexpr unsigned TILE_H = 4;
constexpr unsigned TILE_W = 512;

__tile_global__ void rgba2grayscale_tile(uint8_t *__restrict__ input,
                                         uint8_t *__restrict__ output,
                                         unsigned h, unsigned w,
                                         unsigned in_pitch, unsigned out_pitch) {
    namespace ct = ::cuda::tiles;
    using namespace ct::literals;

    // block index within the grid: grid.x is the TILE_H row-tiles, grid.y is the TILE_W col-tiles
    auto [bx, by, bz] = ct::bid();

    // input view: 3D (row, pixel, channel) so the tile compiler can pick the
    // load width for the 4-byte pixels itself
    auto in_extents = ct::extents{h, w, channel};
    auto in_strides = ct::strides{in_pitch, 4_ic, 1_ic};
    auto input_mapping = ct::layout_strided_mapping{in_extents, in_strides};


    const auto input_aligned = ct::assume_aligned(input, 16_ic);//, 16_ic); 
    const auto output_aligned = ct::assume_aligned(output, 16_ic);//, 16_ic); 
    auto view_in = ct::partition_view{ct::tensor_span{input_aligned, input_mapping},
                                      ct::shape<TILE_H, TILE_W, channel>{}};

    // output view: one gray byte per pixel, row pitch out_pitch (padded)
    auto out_extents = ct::extents{h, w, 1};
    auto out_strides = ct::strides{out_pitch, 1_ic, 1_ic};
    auto out_mapping = ct::layout_strided_mapping{out_extents, out_strides};

    auto view_out = ct::partition_view{ct::tensor_span{output_aligned, out_mapping},
                                       ct::shape<TILE_H, TILE_W, 1>{}};

    // load the whole RGBA tile for this block (masked at edges)
    auto tile_rgba = view_in.load_masked(bx, by, 0);

    // extract one (TILE_H, TILE_W, 1) subtile per channel
    auto channel_shape = ct::shape<TILE_H, TILE_W, 1>{};
    auto tile_r = ct::extract(tile_rgba, channel_shape, 0, 0, 0);
    auto tile_g = ct::extract(tile_rgba, channel_shape, 0, 0, 1);
    auto tile_b = ct::extract(tile_rgba, channel_shape, 0, 0, 2);

    // convert to float and combine with the standard luma coefficients
    auto tile_gray = 0.2126f * ct::element_cast<float>(tile_r)
                   + 0.7152f * ct::element_cast<float>(tile_g)
                   + 0.0722f * ct::element_cast<float>(tile_b);

    // truncate back to 8-bit gray and store (masked at edges)
    auto tile_gray_u8 = ct::element_cast<uint8_t>(tile_gray);
    view_out.store_masked(tile_gray_u8, bx, by, 0);
}

int main(int argc, char **argv) {
    std::string filename = "./images/input.png";
    // load png
    unsigned h, w;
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
    // execute the tile kernel

    // one tile block per (TILE_W) x (TILE_H) tile of pixels;
    // the tile compiler picks the block's thread count
    // (grid.x is the block index along the tile's first dimension,
    // which is the TILE_H rows dimension; grid.y is the TILE_W columns)
    auto launch_tile = [&]() {
        dim3 grid(divUp(h, TILE_H), divUp(w, TILE_W));
        rgba2grayscale_tile<<<grid, 1, shm, stream>>>(
                input_device, output_device, h, w, pitch_device_rgb,
                pitch_device_gray);
    };

#ifdef BENCHMARK
    constexpr int number_of_warmup_iterations = 10;
    constexpr int number_of_benchmark_iteraions = 100;

    // warmup runs, not timed
    for (int i = 0; i < number_of_warmup_iterations; ++i)
        launch_tile();
#endif

    CudaCheck(cudaEventRecord(start, stream))
#ifdef BENCHMARK
    for (int i = 0; i < number_of_benchmark_iteraions; ++i)
        launch_tile();
#else
    launch_tile();
#endif

    CudaCheck(cudaEventRecord(stop, stream))
    CudaCheck(cudaEventSynchronize(stop))
    CudaCheckError();
    float elapsedTime;
    CudaCheck(cudaEventElapsedTime(&elapsedTime, start, stop))

    // This timing is relatively unreliable if we only run the kernel once
    // in Nsight compute we will get stable timing as it records the kernel and
    // reruns it to sample another alternative is to use the benchmark executable
    printf("Elapsed time for tile IR kernel: %f ms\n", elapsedTime);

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
