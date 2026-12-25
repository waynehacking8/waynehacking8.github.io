---
description: "A correct matrix multiplication can run at 8% of the speed of NVIDIA's own library. Four pictures to try show where the time goes and what brings it back."
date: "2026-12-25"
updated: "2026-12-25"
language: "en"
hero: tilesize
image: "https://wayne.is-a.dev/assets/blog/learn-cuda-matmul/cover-pipeline.png"
tags:
  - CUDA
  - Kernels
  - Performance
---

# Learn CUDA: Why a Correct Kernel Runs at 8% of the Library

A large part of the work in an LLM is matrix multiplication. The direct way to write it for a GPU is a few lines long, gives the right answer, and is very slow. In [learn-cuda](https://github.com/gau-nernst/learn-cuda), a public notebook of kernels by the developer gau-nernst, that first version reaches [8.49% of the speed of cuBLAS](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_simt/README.md), NVIDIA's own library. The last version reaches 92.44% on the same card.

The answer is the same in both, and what changes is how the numbers travel. This post explains the four ideas behind most of that gap. Each one has a picture you can change yourself. The [CUDA guide on this site](pp-intro.md) covers the basics if threads and blocks are new to you.

## The whole path

A **kernel** is a function that runs on the GPU in many threads at once. The threads work in groups of 32, called **warps**, and several warps form a **thread block**. The numbers they multiply pass through three kinds of memory:

1. **Global memory** holds the full matrices. It is large, and it is the farthest away.
2. **Shared memory** is on the chip. The threads of one block share it, and it holds only a small part of each matrix.
3. **Registers** belong to one thread, and only values in registers can be multiplied.

The units that multiply are fast, so in a slow kernel they mostly wait. Every idea below removes one kind of waiting on this path:

| Where the time goes | What helps | Section |
| --- | --- | --- |
| The same value is fetched again and again | Work in tiles | [Fewer fetches](#fetch-each-value-fewer-times) |
| A fetch brings data that nobody asked for | Read neighbors | [Neighbors](#read-values-that-lie-together) |
| Threads want the same part of shared memory | Change the layout | [Banks](#spread-the-reads-over-the-banks) |
| Nothing is computed during a load | Load the next piece early | [Overlap](#compute-while-the-next-piece-loads) |

## Who else solves this

Most people never write this kernel, because others have. They all use the same four ideas and differ in who applies them.

- [cuBLAS](https://docs.nvidia.com/cuda/cublas/) is ready to call. Its source is closed, so you can measure it but not read it.
- [CUTLASS](https://github.com/NVIDIA/cutlass) is NVIDIA's open set of C++ templates. Its [guide to an efficient kernel](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md) names the same ideas, and you choose the sizes and layouts.
- [Triton](https://triton-lang.org/main/index.html) takes a kernel written in Python for one tile. Its compiler then chooses the layout and arranges the loads.
- learn-cuda and [Alex Armbruster's walk-through](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html) write it all by hand, one change at a time. That makes them good to learn from, because every change has its own measurement.

## Fetch each value fewer times

One value of the result needs a whole row of A and a whole column of B. The value beside it needs the same row again. If every thread fetches its own row and column, a row of A is fetched once for every column of the result.

A **tile** is a small square of the matrix. When a block computes a whole tile of the result, it fetches the needed rows and columns once. It keeps them in shared memory, and all its threads read them there. The picture at the top counts the fetches. Twice the tile size means half the fetches and four times the shared memory.

For real matrices the difference is large. With 4,096 by 4,096 values of two bytes, computing one value at a time asks for about 275 GB. Tiles of 128 by 128 ask for about 2.1 GB.

The measurements hold a surprise, though. In learn-cuda, tiles in shared memory alone moved the kernel only from 8.49% to 9.91%. The large jump came later, from 12.22% to 53.48%. In that step each thread also computed a small tile of its own and kept its inputs in registers. The same idea has to be applied at every level of memory, because threads can wait for shared memory as well.

## Read values that lie together

The next question is what one fetch costs. Global memory does not hand out single values. NVIDIA's guide says that the reads of one warp are combined into [as many 32-byte transactions as it takes to serve all its threads](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory). I call the 32 bytes of one transaction a segment, as the guide does in its figures.

<!-- scene: segments -->

A C++ matrix is usually stored row by row. Threads that read along a row therefore ask for neighbors. Threads that read down a column ask for values that are a whole row apart, and each of them costs a full segment. This is why a kernel reads a tile along its rows, even when it will use the columns.

## Spread the reads over the banks

Now the tile is in shared memory, and a new kind of waiting appears. Shared memory is divided into [32 banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks), and each bank delivers four bytes per clock cycle. The first four bytes lie in bank 0, the next four in bank 1, and after bank 31 it starts again at bank 0. When threads ask one bank for different values, the hardware splits the read into several, one after another. This is a **bank conflict**.

Tensor Cores, the units that multiply small matrices, make this easy to run into. The instruction that feeds them, [`ldmatrix`](https://docs.nvidia.com/cuda/parallel-thread-execution/), loads a matrix of 8 by 8 values from eight rows of a tile. The kernels in learn-cuda keep 64 values of two bytes in each row. That is 128 bytes, exactly one line across the 32 banks.

<!-- scene: banks -->

There are two repairs. **Padding** leaves some bytes empty after each row, so the next row starts in other banks. A **swizzle** is a fixed rule that stores the pieces of each row in another order. It costs no memory, but every write and every read has to follow the rule. The one in the picture takes the column number and the row number and combines their bits with XOR:

```cpp
// column and row count pieces of 16 bytes and rows of the tile
int stored_at = column ^ (row % 8);
```

Row 0 stays as it is. In row 1 each pair of neighbors swaps places. No two rows put the same column in the same place, so eight rows always use all eight groups of banks.

## Compute while the next piece loads

One kind of waiting is left. A block works through its rows and columns in pieces: load a piece into shared memory, compute with it, load the next one. If there is room for one piece only, the next load has to wait until the current piece is used up.

<!-- scene: pipeline -->

This is called **pipelining**, or double buffering. On NVIDIA GPUs it needs a copy that runs in the background. The instruction `cp.async` copies from global to shared memory without passing through registers. The threads go on with other work until they need the data. CUTLASS describes the same [overlap of loads and compute](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md#pipelining), and in Triton the setting [`num_stages`](https://github.com/triton-lang/triton/blob/main/python/triton/language/core.py) says how many pieces are under way at once.

## What each change brought

learn-cuda measured one change after another for matrices of 4,096 by 4,096 values in BF16, a format of two bytes. The [table there](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md) lists two GPUs, and the numbers are trillions of operations per second:

| Kernel | A100 | RTX 5090 |
| --- | --- | --- |
| Tiles and Tensor Cores | 59.92 | 140.66 |
| Copies with `cp.async` | 64.94 | 152.91 |
| Padding | 166.78 | 160.47 |
| Swizzle in place of padding | 190.94 | 177.42 |
| Two buffers, better swizzle code | 220.77 | 177.66 |
| cuBLAS | 244.40 | 177.05 |

Three things are worth reading out of it:

1. **On the A100, the banks mattered most.** Padding alone made the kernel 2.6 times as fast. Armbruster also found that removing the conflicts [about doubled the speed](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html), on a T4.
2. **On the 5090, the same change brought 5%.** The notebook does not explain the difference. My guess is that the Tensor Cores of this card finish later, so the slow reads are partly hidden behind them. I have not tested it.
3. **Two buffers helped the A100 and did nothing for the 5090.** That kernel was already as fast as cuBLAS there. It probably had little waiting left to remove.

The table leaves out one version between the last two kernels. It should have been a small improvement, and on the A100 it was slower, at 160.42. The author lists that as an open question.

## Find out which wait you have

The lesson I take from the two columns is to measure first. The same repair is worth 2.6 times on one GPU and 5% on another. [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), NVIDIA's profiler for kernels, shows what the warps wait for. In the four pictures, each wait looks like this:

- **Many fetches of the same data.** The kernel moves far more bytes than the matrices hold. Larger tiles help, first in shared memory and then in registers.
- **Data that nobody uses.** The bytes moved are more than the bytes asked for. Look for reads that walk down a column.
- **Conflicts in shared memory.** The profiler counts more passes over shared memory than the ideal number. Treat this with care, because on some chips [the counters missed the conflicts of `ldmatrix`](https://forums.developer.nvidia.com/t/278716). A padded version that runs faster is the better proof.
- **Gaps between compute steps.** Try a second buffer, and check that the load is not the slower half.

## Exercises

The first three can be answered with the pictures.

1. Padding of 16 bytes gives one turn. How many turns does padding of 32 bytes give, and why is more padding worse here?
2. A warp reads every third value. How many segments does it fetch, and does the place of the first value change that?
3. A load takes 6 and a compute step takes 3. How busy is compute with one buffer, and with two?
4. Take the tiled kernel from the [CUDA guide](pp-intro.md#matrix-multiplication), let each thread compute a tile of 4 by 4 values in registers, and measure both versions.

??? note "Answers to 1, 2 and 3"

    1. Two turns. A row is now 160 bytes, so each row starts 8 banks after the one before it. After four rows the start is back at the first bank, and rows 0 and 4 meet.
    2. Twelve, when the first value is at place 0. The last value lies 93 places later, so some later starts reach a thirteenth segment.
    3. With one buffer, 3 of every 9, or 33%. With two buffers, 3 of every 6, or 50%, because the load is still the slower half.

To go on, read [how a Tensor Core kernel is written](notes-cuda-tensor-core-gemm.md) on this site, then the kernels of [learn-cuda](https://github.com/gau-nernst/learn-cuda/tree/main/02_matmul_sm80) in their order. The [bank conflict visualizer](https://gau-nernst.github.io/bank-conflict/) by the same author lets you try your own swizzle rule on other tile sizes.

## Sources

- [learn-cuda](https://github.com/gau-nernst/learn-cuda) by gau-nernst, read at the commit of 3 October 2026. All measurements in this post are from there, except the one by Armbruster.
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), NVIDIA: segments, banks and conflicts.
- [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), NVIDIA: `ldmatrix` and `cp.async`.
- [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html), Alex Armbruster, 2024.
- [Developing CUDA kernels for GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md), NVIDIA CUTLASS. The cover is its pipeline figure.
