---
description: "From naive GEMM to shared-memory tiling and WMMA: how data moves in each kernel, where it stalls, and how to compare it with cuBLAS."
date: "2026-05-31"
updated: "2026-12-25"
language: "en"
hero: gemm
image: "https://wayne.is-a.dev/assets/blog/cuda/cover-cutlass.png"
tags:
  - CUDA
  - Tensor Cores
  - Performance
---

# From Naive GEMM to WMMA: Where Each CUDA Kernel Stalls

Matrix multiplication, called GEMM (general matrix multiply), sits underneath the linear layers and attention projections of an LLM. A GEMM kernel can give correct results and still run far below what the GPU can do, because its arithmetic units wait for data. This post follows one GEMM through three kernels, which are functions that run on the GPU. The last one uses Tensor Cores, units built for small matrix products. Each step moves the bottleneck, and I expect faster arithmetic alone to leave the kernel waiting on memory.

## The path the data takes

If CUDA is new to you, read the [CUDA guide on this site](pp-intro.md) first. A kernel runs as many threads, which are grouped into thread blocks, and all the blocks of one launch form the grid.

The two input matrices, A and B, start in **global memory**, which is large, slow and far from the arithmetic. A thread block can first copy a **tile** (a small square of a matrix) into **shared memory** on the chip. Threads then load from there into their **registers**, where either ordinary CUDA cores or Tensor Cores multiply and add. The threads do this in groups of 32 called **warps**.

A kernel runs only as fast as the slowest step on that path. The naive version does little arithmetic for each byte it loads, a ratio called **arithmetic intensity**. It fetches the same values from global memory again and again, so tiling fixes that by reusing each tile. WMMA then speeds up the arithmetic by handing it to Tensor Cores, and the three sections below follow that order.

## Who else builds this path

You rarely have to write it yourself. [cuBLAS](https://docs.nvidia.com/cuda/cublas/) is NVIDIA's ready-made matrix library, and [CUTLASS](https://github.com/NVIDIA/cutlass) offers open templates that build a tiled kernel [level by level](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/). [Triton](https://triton-lang.org/main/index.html) lets you write such a kernel in Python, one block of data at a time. On CPUs, [BLIS](https://github.com/flame/blis) follows the same idea of tiles that feed a small inner kernel.

## Naive GEMM: memory-bound by construction

The first kernel uses no stop on the way, so each thread goes to global memory for everything it needs. It gives one thread to each element `C[i][j]` of the result, and that thread walks along `k`:

```
for (k = 0; k < K; k++)
    C[i][j] += A[i][k] * B[k][j];
```

The result is correct and slow, because every thread reads a whole row of `A` and a whole column of `B` by itself. If `C` has 1,024 columns, the threads of one row request each element of that row of `A` 1,024 times. Caches absorb some of those requests, but the kernel still does little arithmetic for each byte it moves.

## Tiled GEMM: reuse through shared memory

Tiling adds the stop in shared memory, so that one trip to global memory serves many threads. The threads of a block load a tile of `A` and `B` together and then repeat four steps along `k`:

1. Load a `TILE × TILE` block of `A` and `B` into shared memory.
2. Call `__syncthreads()`, so that no thread reads before the tiles are complete.
3. Add each thread's partial product from the shared tiles to its sum.
4. Synchronize again and load the next tile.

The [CUDA guide on this site](pp-intro.md#matrix-multiplication) has this kernel in full. Each loaded value now serves a whole row or column of the output tile, which raises the arithmetic done per byte. Whether that makes arithmetic the limit depends on tile size, layout, matrix shape and occupancy. Occupancy is the share of its possible warps that a multiprocessor, a group of GPU cores, keeps active.

## Tensor Cores through WMMA

Once data arrives fast enough, the next limit is the arithmetic, and Tensor Cores raise it. A Tensor Core multiplies small matrices in one step that all 32 threads of a warp take together, and CUDA C++ reaches it through the WMMA (Warp Matrix Multiply-Accumulate) API. In the kernel below one warp computes one 16×16 tile of `C`, with half-precision (FP16) inputs and FP32 running sums.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/cuda/fig_warp_tile.svg" alt="Matrices A, B and C drawn as squares, each a tile of 16 by 16 values. For one tile of C, the warp goes through one row of tiles in A and one column of tiles in B. In each step it loads one tile of each, multiplies them and adds the product to its sum. The next step moves one tile to the right in A and one tile down in B. After the last step the sum is stored in C" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> What one warp does in the kernel below.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

A **fragment** holds such a tile in pieces spread over the registers of the warp's 32 threads. Because the API does not say which thread holds which element, you load, multiply and store fragments as a whole.

```cpp
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda::wmma;

// C = A * B. A is M x K, row major. B is K x N, column major.
// C is M x N, row major. M, N and K are multiples of 16.
// Launch: grid (M / 16, N / 16), 32 threads per block (one warp).
__global__ void wmmaGemm(const __half* A, const __half* B, float* C,
                         int M, int N, int K)
{
    int i0 = blockIdx.x * 16;  // first row of this tile
    int j0 = blockIdx.y * 16;  // first column of this tile

    fragment<matrix_a, 16, 16, 16, __half, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, __half, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float>          c_frag;

    fill_fragment(c_frag, 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        load_matrix_sync(a_frag, A + i0 * K + k0, K);
        load_matrix_sync(b_frag, B + j0 * K + k0, K);
        mma_sync(c_frag, a_frag, b_frag, c_frag);  // Tensor Core MMA
    }
    store_matrix_sync(C + i0 * N + j0, c_frag, N, mem_row_major);
}
```

This compiles with CUDA 13.5 for compute capability 8.0, but I did not run it on a GPU. To stay short it loads straight from global memory, so its only reuse is inside one 16×16 tile. A production kernel would keep the shared memory stop from the version above and feed the Tensor Cores from there.

WMMA also limits which data types you can use. The [programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions) lists FP16, BF16, TF32 and FP64 as floating-point inputs, plus integer types. It lists neither FP8 nor FP4. For those, use CUDA's newer [tile programming](https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/matrix_multiplication.html), a library such as cuBLAS, or PTX, NVIDIA's intermediate assembly.

## Comparing against cuBLAS on the same shape

cuBLAS is the baseline to compare against, because a production system would call it. NVIDIA does not publish its kernels. CUTLASS shows what a fast GEMM does, such as [tiles at block, warp and thread level, and double buffering](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/). A ratio to cuBLAS only means something under matched conditions, and it needs the absolute throughput beside it.

I measured none of these kernels, so the table shows where I expect each one to stall, judging from how it moves data:

| Kernel | Where it stalls first |
| --- | --- |
| Naive | Global memory loads |
| Tiled (shared memory) | Global memory or the CUDA cores, depending on tile size |
| WMMA as written above | Global memory, since the Tensor Cores now wait for data |
| cuBLAS | The baseline for the selected shape and algorithm |

To make a result reproducible, state the GPU, matrix shape, precision, warm-up, timing method and cuBLAS algorithm. Give the throughput in TFLOP/s (trillions of floating-point operations per second) and keep different GPU generations apart. [Nsight Compute](https://docs.nvidia.com/nsight-compute/), NVIDIA's kernel profiler, then shows whether the limit is memory throughput, Tensor Core use or occupancy.

## From WMMA to Blackwell `tcgen05`

Tensor Core code does not carry over freely between GPU generations, because the instructions change. Hopper (compute capability 9.0, NVIDIA's version number for what a GPU can do) added the `wgmma` instructions, which work across a group of four warps. Datacenter Blackwell (`sm_100`) then added a new family, `tcgen05`, whose `tcgen05.mma` is [listed for the `sm_100` and `sm_110` families](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions).

The [RTX PRO and GeForce Blackwell cards](https://developer.nvidia.com/cuda/gpus) are a separate compile target and do not get `tcgen05`. There the `mma` instruction gains block-scaled FP8 and FP4 forms instead, so code for one path does not run on the other.

## Exercises

1. A naive kernel assigns one thread to each output element and runs far below peak. Which quantity is too low, and why?
2. Name the four things that decide whether a tiled kernel becomes compute-bound.
3. A report says "WMMA reaches 60% of cuBLAS" and gives nothing else. Which missing items stop you from reproducing it?
4. A WMMA kernel reaches a meaningful fraction of the cuBLAS result on one GPU generation. May you quote that ratio for a different generation?

??? success "Answers"
    1. Arithmetic intensity, the FLOPs per byte. Every thread re-reads whole rows of `A` and columns of `B` from global memory, so the arithmetic units wait on loads.
    2. Tile size, occupancy, layout, and matrix shape.
    3. All of them: the GPU, matrix shape, precision, warm-up, timing method, cuBLAS algorithm, and the measured TFLOP/s behind the ratio.
    4. No. Results for different GPU generations stay separate.

## References

1. NVIDIA. [CUDA C++ Programming Guide: Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions). The specification for WMMA fragments, layouts and supported types.
2. NVIDIA. [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html). Which targets get `wgmma`, `tcgen05` and block-scaled `mma`.
3. NVIDIA Developer. [CUTLASS: Fast Linear Algebra in CUDA C++](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/). Tiles at block, warp and thread level.
