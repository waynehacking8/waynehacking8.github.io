---
description: "From naive GEMM to shared-memory tiling and WMMA and comparisons against cuBLAS on the same GPU."
date: "2026-05-31"
updated: "2026-07-21"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/wmma-tile.webp"
tags:
  - CUDA
  - Tensor Cores
  - Performance
---

# From Naive GEMM to WMMA: Where Each CUDA Kernel Stalls

*2026-05-31 · updated 2026-07-21 · CUDA / GPU kernels*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/wmma-tile.webp" alt="NVIDIA WMMA warp tile structure" loading="eager" decoding="async">
  <figcaption><strong>Figure 1.</strong> WMMA warp-level tile structure. One warp's tile splits into several A, B and accumulator fragments (the 4×2 grid on the right), and each matrix-multiply-accumulate works on one set of fragments.<span class="pb-cap-src">Source: <a href="https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/">NVIDIA Developer</a>.</span></figcaption>
</figure>

A GEMM (general matrix multiply) kernel can be correct and still run far below the GPU's peak, and the limit changes with each optimization step. GEMM sits underneath the linear layers and attention projections in an LLM, so the limit matters. This post follows one GEMM through three implementations: one output element per thread, shared-memory tiling, and WMMA at the level of a warp (32 threads executing together). It names where each version stalls and says how to compare each with cuBLAS (NVIDIA's GPU matrix library) on the same GPU.

## GEMM in a transformer forward pass

A transformer forward pass contains a stack of matrix multiplications. GEMM performance determines much of the cost of linear projections. The kernel’s memory traffic, tile shape, and precision decide how closely it approaches the GPU’s compute throughput. The three versions below expose those constraints one at a time.

## Naive GEMM: memory-bound by construction

The textbook kernel assigns one thread per output element `C[i][j]` and loops over `k`:

```
C[i][j] = Σ_k A[i][k] * B[k][j]
```

It is correct and slow. Every thread re-reads entire rows of `A` and columns of `B` from global memory, so the same values are fetched from DRAM hundreds of times. The arithmetic units wait on loads because arithmetic intensity (FLOPs per byte) is too low to approach peak compute.

## Tiled GEMM: reuse through shared memory

Shared-memory tiling changes the data path. Threads in a block cooperatively load a tile of `A` and `B` into on-chip shared memory. They reuse those values for partial sums and then advance along `k`:

1. Load a `TILE × TILE` block of `A` and `B` into shared memory with coalesced accesses.
2. Call `__syncthreads()`.
3. Accumulate each thread’s partial product from the shared tiles.
4. Synchronize again and load the next tile along `k`.

Tiling increases reuse before another global-memory load. Whether the kernel becomes compute-bound depends on tile size, occupancy (active warps as a share of the maximum per multiprocessor), layout, and matrix shape. Tiling alone does not guarantee that transition.

## Tensor Cores through WMMA

Tiling can saturate CUDA cores. Tensor Cores are a separate execution unit for matrix-multiply-accumulate instructions, for example a 16×16×16 `D = A·B + C` operation per warp with half-precision inputs and FP32 accumulation. CUDA C++ exposes this path through the WMMA (Warp Matrix Multiply-Accumulate) API:

```cpp
using namespace nvcuda::wmma;
fragment<matrix_a, 16,16,16, half, row_major> a_frag;
fragment<matrix_b, 16,16,16, half, col_major> b_frag;
fragment<accumulator, 16,16,16, float>        c_frag;

fill_fragment(c_frag, 0.0f);
for (int k = 0; k < K; k += 16) {
    load_matrix_sync(a_frag, A + ..., lda);
    load_matrix_sync(b_frag, B + ..., ldb);
    mma_sync(c_frag, a_frag, b_frag, c_frag);   // Tensor Core MMA
}
store_matrix_sync(C + ..., c_frag, ldc, mem_row_major);
```

Supported fragment shapes, layouts, and precision combinations depend on the GPU architecture. This kernel is shortened. The [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-matrix-functions) defines the exact requirements.

WMMA assigns each fragment to a warp. The API exposes fragment load, MMA, and store operations. It gives no stable per-thread element mapping. Inputs may use FP16 or BF16 (and FP8 or FP4 on newer architectures), while accumulation commonly uses FP32.

## Comparing against cuBLAS on the same shape

cuBLAS is the production baseline. It uses register tiling, double buffering, swizzled layouts, and architecture-specific tuning. Even so, a specialized hand-written kernel can exceed a selected cuBLAS path on some shapes. Report both the absolute throughput and the ratio to cuBLAS under matched conditions.

| Kernel| Typical regime|
| --- | --- |
| Naive | A few percent of peak; memory-bound|
| Tiled (shared memory)| Higher reuse; often still CUDA-core bound|
| WMMA (Tensor Core)| A meaningful fraction of the matched cuBLAS result|
| cuBLAS | Production baseline for the selected shape and algorithm (100%)|

A reproducible result needs the GPU, matrix shape, precision, warm-up, timing method, cuBLAS algorithm, and measured TFLOP/s (trillions of floating-point operations per second). Put the cuBLAS ratio beside those values. Keep results for different GPU generations separate. Nsight Compute (NVIDIA's kernel profiler) can then identify whether the remaining limit is memory throughput, Tensor Core utilization, or occupancy.

## From WMMA to Blackwell `tcgen05`

Each GPU generation changes the precision and tile shapes accepted by the MMA unit. Hopper added FP8. Blackwell adds FP4 and a new Tensor Core instruction generation, `tcgen05`. The warp-level WMMA path remains useful background, but Blackwell kernels use different data movement and instruction interfaces, as the [NVIDIA Blackwell Architecture Technical Brief](https://resources.nvidia.com/en-us-blackwell-architecture) summarizes.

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

1. NVIDIA. [CUDA C++ Programming Guide: Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-matrix-functions). The specification for WMMA fragments, layouts, and synchronization requirements.
2. NVIDIA. [NVIDIA Blackwell Architecture Technical Brief](https://resources.nvidia.com/en-us-blackwell-architecture). Used for the generation-level Tensor Core and low-precision capability summary.
3. NVIDIA Developer. [CUTLASS: Fast Linear Algebra in CUDA C++](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/). Source of Figure 1.
