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

A large part of the work in an LLM is matrix multiplication. The direct way to write it for a GPU is a few lines long, gives the right answer, and is very slow. In [learn-cuda](https://github.com/gau-nernst/learn-cuda), a public notebook of kernels by the developer gau-nernst, that first version reaches [8.49% of the speed of cuBLAS](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_simt/README.md), NVIDIA's own library. The last version of that series reaches 92.44% on the same card, an RTX 4070 Ti SUPER.

Both versions give the same answer. What changes is how the numbers travel. In that series, a little over half of the gain came from working in tiles, small squares of the matrix. A second series in the notebook uses Tensor Cores, the units that multiply small matrices. There the layout of shared memory brought the most on one of two cards. This post explains four ideas from this work, and each one has a picture you can change yourself. The [CUDA guide on this site](pp-intro.md) covers the basics if threads and blocks are new to you.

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

Most people never write this kernel, because others have. The choices differ in who applies the ideas: a library, a compiler or you.

- [cuBLAS](https://docs.nvidia.com/cuda/cublas/) is ready to call. Its source is closed, so you can measure it but not read it.
- [CUTLASS](https://github.com/NVIDIA/cutlass) is NVIDIA's open set of C++ templates. Its [guide to an efficient kernel](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md) names the same ideas, and you choose the sizes and layouts.
- [Triton](https://triton-lang.org/main/index.html) takes a kernel written in Python for one tile. Its compiler does the work inside the tile.
- learn-cuda and [Alex Armbruster's walk-through](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html) write it all by hand, step by step. That makes them good to learn from, because each step has its own measurement. Some steps hold two or three changes.

## Fetch each value fewer times

One value of the result needs a whole row of A and a whole column of B. The value beside it needs the same row again. If every thread fetches its own row and column, a row of A is fetched once for every column of the result.

A **tile** is a small square of the matrix. When a block computes a whole tile of the result, it fetches the needed rows and columns once. It keeps them in shared memory, and all its threads read them there. The picture at the top counts the fetches. Twice the tile size means half the fetches and four times the shared memory.

For real matrices the difference is large. With 4,096 by 4,096 values of two bytes, computing one value at a time asks for about 275 GB. Tiles of 128 by 128 ask for about 2.1 GB.

The measurements hold a surprise, though. In learn-cuda, tiles in shared memory alone moved the kernel only from 8.49% to 9.91%. Larger tiles, with 64 results for each thread, brought it to 12.22%. The large jump, to 53.48%, came when each thread worked on its 64 results as one small tile and kept the inputs in registers. Shared memory is close, but reading it takes time too. So the idea is applied twice: a block saves trips to global memory, and a thread saves trips to shared memory.

## Read values that lie together

The next question is what one fetch costs. Global memory does not hand out single values. NVIDIA's guide says that the reads of one warp are combined into [as many 32-byte transactions as it takes to serve all its threads](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory). I call the 32 bytes of one transaction a segment, as the guide does in its figures.

<!-- scene: segments -->

A C++ matrix is usually stored row by row. Threads that read along a row therefore ask for neighbors. Threads that read down a column ask for values that are a whole row apart, and each of them costs a full segment. This is why a kernel reads a tile along its rows, even when it will use the columns.

## Spread the reads over the banks

Now the tile is in shared memory, and a new kind of waiting appears. Shared memory is divided into [32 banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks), and each bank delivers four bytes per clock cycle. The first four bytes lie in bank 0, the next four in bank 1, and after bank 31 it starts again at bank 0. When threads ask one bank for different values, the hardware splits the read into several, one after another. This is a **bank conflict**.

Tensor Cores make this easy to run into. The instruction that feeds them, [`ldmatrix`](https://docs.nvidia.com/cuda/parallel-thread-execution/), loads a matrix of 8 by 8 values from eight rows of a tile. The kernels in learn-cuda keep 64 values of two bytes in each row. That is 128 bytes, exactly one line across the 32 banks. Every row therefore starts at bank 0, and the eight rows of one load want the same banks.

<!-- scene: banks -->

There are two repairs. **Padding** leaves some bytes empty after each row, so the next row starts in other banks.

A **swizzle** is a fixed rule that stores the pieces of each row in another order. It costs no memory. The notebook prefers it for that reason, because padding takes [space that would otherwise serve as cache](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md). The price is that every write and every read has to follow the rule. The one in the picture takes the column number and the row number and combines their bits with XOR:

```cpp
// column: which 16-byte piece of the row. row: which row of the tile.
int stored_at = column ^ (row % 8);
```

Row 0 stays as it is. In row 1 each pair of neighbors swaps places. No two rows put the same column in the same place, so eight rows always use all eight groups of banks.

## Compute while the next piece loads

One kind of waiting is left. A block works through its rows and columns in pieces: load a piece into shared memory, compute with it, load the next one. If there is room for one piece only, the next load has to wait until the current piece is used up.

<!-- scene: pipeline -->

This is called **pipelining**, or double buffering. On NVIDIA GPUs it needs a copy that runs in the background. The instruction `cp.async` copies from global to shared memory without passing through registers. The threads go on with other work until they need the data. CUTLASS describes the same [overlap of loads and compute](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md#pipelining), and in Triton the setting [`num_stages`](https://github.com/triton-lang/triton/blob/main/python/triton/language/core.py) says how many pieces are under way at once.

## What each change brought

The second series in learn-cuda starts where the first one ended: it already works in tiles, and it uses Tensor Cores. It was measured for matrices of 4,096 by 4,096 values in BF16, a format of two bytes. The [table there](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md) lists two GPUs, and the numbers are trillions of operations per second:

| Kernel | A100 | RTX 5090 |
| --- | --- | --- |
| Tiles and Tensor Cores | 59.92 | 140.66 |
| Copies with `cp.async` | 64.94 | 152.91 |
| Padding | 166.78 | 160.47 |
| Swizzle in place of padding | 190.94 | 177.42 |
| Two buffers and several smaller changes | 220.77 | 177.66 |
| cuBLAS | 244.40 | 177.05 |

Three things are worth reading out of it:

1. **On the A100, the banks mattered most.** Padding alone made the kernel 2.6 times as fast. Armbruster also found that removing the conflicts [about doubled the speed](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html), on an older card, the T4.
2. **On the 5090, the same change brought 5%.** The notebook does not explain the difference. My guess is that reading shared memory was not the slowest step on this card. I have not tested it.
3. **The last step does not show what two buffers bring.** That kernel also loads B in larger pieces and computes addresses in a cheaper way. Its swizzle code is better too. On the A100 the whole package gave 16%. On the 5090 it gave nothing, but the kernel before it was already as fast as cuBLAS.

The table leaves out the version between the swizzle and the two buffers. It had the larger loads and the cheaper addresses, but still one buffer. On the A100 it was slower than the swizzle version, at 160.42, and the author lists that as an open question.

## Find out which wait you have

The same repair is worth 2.6 times on one GPU and 5% on another, so measure before you repair. [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), NVIDIA's profiler for kernels, has a number for each of the four waits. This command prints the memory tables and saves everything to a file for its window:

```bash
ncu --section MemoryWorkloadAnalysis_Tables \
    --section SourceCounters \
    --page details -o profile ./your_program
```

| Wait | Where to look | What it tells you |
| --- | --- | --- |
| The same value is fetched again | L1/TEX table, bytes of global loads | Many times the size of A and B means repeated fetches |
| A fetch brings unused data | L1/TEX table, `Sectors/Req` | For 32 threads the ideal is 4 with reads of four bytes and 16 with reads of 16 bytes. 32 is the worst |
| Threads want the same bank | Source page, `L1 Wavefronts Shared Excessive` | The turns that a better layout would save |
| Compute waits for a load | Source page, warp stall reasons | For ordinary loads, `Long Scoreboard` is the wait for global memory |

The words differ from the ones in the pictures. A sector is a segment of 32 bytes, so `Sectors/Req` is the first number of the segments picture. A wavefront is a turn. Repair the last wait last: the first two also show up as `Long Scoreboard`, and a second buffer does not remove them.

In a kernel that already uses `cp.async`, look at the stalls on the instruction that waits for the copy. I found no NVIDIA text that names their reason.

For `ldmatrix`, use the source page and not the shared memory table. On an RTX 2080 Ti that table showed no conflicts for a load that had 28. An NVIDIA employee explained that [the counters of that chip miss this instruction](https://forums.developer.nvidia.com/t/278716).

## Exercises

The first three can be answered with the pictures, and the last one with a line of arithmetic.

1. Padding of 16 bytes gives one turn. How many turns does padding of 32 bytes give, and why is it worse than 16?
2. A warp reads every third value of four bytes. How many segments does it fetch, and does the place of the first value change that?
3. A load takes 6 and a compute step takes 3. How busy is compute with one buffer, and with two?
4. Two matrices of 4,096 by 4,096 values in BF16 are multiplied in tiles of 32 by 32. How many bytes does the kernel ask for? How often is each value fetched?

??? note "Answers"

    1. Two turns. A row is now 160 bytes, so each row starts 8 banks after the one before it. After four rows the start is back at the first bank, and rows 0 and 4 meet. With 48 bytes it is one turn again.
    2. Twelve, when the first value is at place 0. The last value lies 93 places later, so some later starts reach a thirteenth segment.
    3. With one buffer, 3 of every 9, or 33%. With two buffers, 3 of every 6, or 50%, because the load is still the slower half.
    4. About 8.6 GB. One value at a time asks for 275 GB, and tiles of 32 divide that by 32. The two matrices hold 67 MB, so each value is fetched 128 times, once for each of the 4,096 / 32 tiles that need it.

To go on, read [how a Tensor Core kernel is written](notes-cuda-tensor-core-gemm.md) on this site, then the kernels of [learn-cuda](https://github.com/gau-nernst/learn-cuda/tree/main/02_matmul_sm80) in their order. With a GPU at hand, profile each of them with the command above and find the number that changed. The [bank conflict visualizer](https://gau-nernst.github.io/bank-conflict/) by the same author lets you try your own swizzle rule on other tile sizes.

## Sources

- [learn-cuda](https://github.com/gau-nernst/learn-cuda) by gau-nernst, read at the commit of 3 October 2026. The measurements in this post are from there, except Armbruster's and the RTX 2080 Ti counts.
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), NVIDIA: the tables, sectors, wavefronts and stall reasons.
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html), NVIDIA: the options of the command.
- [Forum thread on `ldmatrix` and bank conflicts](https://forums.developer.nvidia.com/t/278716), NVIDIA: the RTX 2080 Ti counts.
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), NVIDIA: segments, banks and conflicts.
- [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), NVIDIA: `ldmatrix` and `cp.async`.
- [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html), Alex Armbruster, 2024.
- [Developing CUDA kernels for GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md), NVIDIA CUTLASS. The cover is its pipeline figure.
