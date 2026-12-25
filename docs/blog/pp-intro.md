---
description: "CUDA C/C++ guide covering the execution model, memory hierarchy, occupancy, profiling, streams, synchronization, and kernel optimization."
date: "2025-01-11"
updated: "2026-12-25"
language: "en"
hero: cuda
image: "https://wayne.is-a.dev/assets/blog/cuda-platform.webp"
tags:
  - CUDA
  - Parallel Programming
  - Performance
---

# Intro to CUDA Programming

A CUDA program runs in two places, because the CPU and the GPU each have their own memory. The **host** (the CPU side) copies data to the **device** (the GPU side), launches a function there and copies the results back. That function is called a **kernel**, and many threads run it at once.

The launch arranges those threads as a **grid** of **thread blocks**, and each block runs on one **Streaming Multiprocessor** (SM) of the GPU. Inside the block the threads move in groups of 32 called **warps** ([programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)).

A correct kernel is often slow because of memory. Registers (private to a thread) and shared memory (shared by a block) sit on the chip, while global memory is large and slow. So much of the tuning means going to global memory less often, and reading neighboring addresses when you do.

This guide follows a program in that order: the launch, the threads, the memory, then profiling and the queues of work. I compiled the C++ examples with the CUDA 13.5 compiler for compute capability 9.0 (the Hopper generation), adding declarations where an example lacks them. I did not run them on a GPU, and most of them leave out error checks to stay short.

## Other ways to program a GPU

CUDA targets NVIDIA hardware, and other tools solve the same problem with a different trade. [HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/what_is_hip.html) offers a similar C++ kernel language for AMD GPUs, while [SYCL](https://www.khronos.org/sycl/) uses ISO C++ to reach processors from several vendors. [Triton](https://triton-lang.org/main/index.html) lets you write kernels in Python. If your task is matrix multiplication, [cuBLAS](https://docs.nvidia.com/cuda/cublas/) has ready routines and [CUTLASS](https://github.com/NVIDIA/cutlass) has templates, so you may not need a kernel of your own.

<figure class="pb-article-hero">
  <img src="/assets/blog/cuda-platform.webp" alt="NVIDIA CUDA accelerated computing official visual" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The CUDA accelerated computing platform. The sections below cover the part that runs on the GPU: the execution model, the memory hierarchy and synchronization.<span class="pb-cap-src">Source: <a href="https://developer.nvidia.com/cuda-zone">NVIDIA Developer</a>.</span></figcaption>
</figure>

## CUDA Basics

### The CUDA Programming Model

CUDA (Compute Unified Device Architecture) is NVIDIA's parallel computing platform and programming model.

#### Program Flow
This is the host side of a program:

1. Allocate host and device memory
2. Copy data from host to device
3. Launch the CUDA kernel to compute
4. Copy the results from device back to host
5. Free memory

### Writing Kernel Functions

This part is about the launch: which code runs where, and how the host starts it.

#### Function Type Qualifiers
Three function type qualifiers cover the code in this guide. CUDA's newer tile programming adds two more, which this guide does not use.

1. **`__global__`**
    - Runs on the device
    - Callable from the host or the device
    - Must return `void`

    ```cpp
    __global__ void kernelFunction(float* data)
    {
        // device code
    }
    ```

2. **`__device__`**
    - Runs on the device
    - Callable from the device only

    ```cpp
    __device__ float deviceFunction(float x)
    {
        return x * x;
    }
    ```

3. **`__host__`**
    - Runs on the host
    - Callable from the host only

    ```cpp
    __host__ void hostFunction(float* data)
    {
        // host code
    }
    ```

#### Kernel Launch Syntax

A kernel is launched like this:

```cpp
kernelFunction<<<gridDim, blockDim, sharedMemBytes, stream>>>(parameters);
```

Parameters:

- `gridDim`: the number of blocks, a number or a `dim3`
- `blockDim`: the number of threads per block, a number or a `dim3`
- `sharedMemBytes`: dynamic shared memory size (optional)
- `stream`: the CUDA stream, an ordered queue of GPU work (optional)

### The NVCC Compiler

#### Compilation Flow
What NVCC does:

1. Separate host and device code
2. Compile the device code into PTX (an intermediate assembly) or cubin (a binary for one GPU architecture)
3. Compile the host code
4. Link all object files

#### Common Compiler Options

```bash
# -arch: target GPU. sm_90 is compute capability 9.0.
# -O3: optimize the host code. Device code is already optimized by default.
# -lineinfo: keep source line numbers for profilers.
nvcc -arch=sm_90 -O3 -lineinfo -o myapp source.cu
```

Notes on the important options:

- `-arch`: the GPU architecture to compile for. CUDA 13.0 [removed Maxwell, Pascal and Volta](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html), so it cannot build for `sm_70`
- `-code`: the GPU code actually generated
- `-G`: debug information for device code. It turns off some optimizations, so do not profile such a build
- `-Xptxas`: pass options to the PTX assembler
- `-maxrregcount`: limit the number of registers per thread

The [NVCC chapter](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html) lists these and more.

## Thread Organization and Management

This part is about the threads: how a grid is shaped, how threads wait for each other, and how many to launch.

### Thread Hierarchy

#### Grids, Blocks and Threads
`dim3` builds 1D, 2D or 3D grids and blocks:

```cpp
// 1D configuration
dim3 grid1(numBlocks);
dim3 block1(numThreads);

// 2D configuration
dim3 grid2(numBlocksX, numBlocksY);
dim3 block2(numThreadsX, numThreadsY);

// 3D configuration
dim3 grid3(numBlocksX, numBlocksY, numBlocksZ);
dim3 block3(numThreadsX, numThreadsY, numThreadsZ);

// launch the kernel
kernel<<<grid2, block2>>>(parameters);
```

#### Index Calculation

Multi-dimensional index calculation:

```cpp
__global__ void multiDimKernel(float* data)
{
    // 1D index
    int idx1D = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 2D index
    int idx2D = (blockIdx.y * gridDim.x + blockIdx.x) * (blockDim.x * blockDim.y) +
                 threadIdx.y * blockDim.x + threadIdx.x;
                 
    // 3D index
    int idx3D = ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) *
                (blockDim.x * blockDim.y * blockDim.z) +
                (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
}
```

### Thread Synchronization

#### Synchronization Within a Block
`__syncthreads()` makes every thread of a block wait until all of them reach it. Launch this kernel as one block of 256 threads:

```cpp
__global__ void reverseKernel(float* data)
{
    __shared__ float sharedData[256];
    
    // load the data
    sharedData[threadIdx.x] = data[threadIdx.x];
    __syncthreads();  // every slot is written before anyone reads another's
    
    data[threadIdx.x] = sharedData[255 - threadIdx.x];
}
```

#### Cooperative Groups
Cooperative Groups let you write the synchronization scope explicitly in the code:

```cpp
#include <cooperative_groups.h>
using namespace cooperative_groups;

__global__ void coopKernel(float* data)
{
    // get the current thread group
    thread_block block = this_thread_block();
    
    // group synchronization
    block.sync();
    
    // group size
    int size = block.size();
    
    // thread index within the group
    int idx = block.thread_rank();
}
```

### Tuning the Launch Configuration

#### Estimating Block Size and Occupancy

Occupancy is active warps as a share of the maximum per multiprocessor. The CUDA occupancy API can give a candidate block size first, but the final choice still comes from measurement:

```cpp
__global__ void computeKernel(float* data, int N);

void calculateCandidateConfig(float* data, int N)
{
    int minGridSize;
    int blockSize;
    cudaOccupancyMaxPotentialBlockSize(
        &minGridSize, &blockSize, computeKernel, 0, 0);

    int gridSize = (N + blockSize - 1) / blockSize;
    computeKernel<<<gridSize, blockSize>>>(data, N);
}
```

#### Launching Kernels from the Device
A kernel can launch further kernels, which CUDA calls dynamic parallelism, with the launching grid as the parent and the new one as its child. Old examples make the parent wait by calling `cudaDeviceSynchronize()`, but CUDA 12 removed it. With CUDA 12 or newer, kernel code that calls it [fails to compile by default](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/dynamic-parallelism.html), whichever GPU you build for.

To use the child's results, launch a follow-up kernel into the built-in `cudaStreamTailLaunch` stream, which waits for the parent grid and its children. Only one thread should launch, because otherwise every thread starts its own child grid.

```cpp
#include <cstdio>

__global__ void doubleAll(float* data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        data[idx] *= 2.0f;
}

__global__ void reportFirst(float* data)
{
    printf("data[0] is now %f\n", data[0]);
}

__global__ void parentKernel(float* data, int n)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        doubleAll<<<(n + 255) / 256, 256>>>(data, n);
        reportFirst<<<1, 1, 0, cudaStreamTailLaunch>>>(data);
    }
}
```

To try it, add a `main` that launches `parentKernel` and save everything as `nested.cu`. The flag `-rdc=true` lets the compiler link GPU code from several places, which dynamic parallelism needs:

```bash
nvcc -arch=sm_90 -rdc=true -o nested nested.cu -lcudadevrt
```

## Memory Management and Optimization

This part is about the memory: where data sits and how the threads of a warp read it.

### Memory Types

#### Global Memory

- The largest memory space
- Accessible by all threads
- Higher access latency

Allocation and use:

```cpp
// the traditional way
float *d_data;
cudaMalloc(&d_data, size);
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);

// with unified memory: one pointer for CPU and GPU, explained below
float *u_data;
cudaMallocManaged(&u_data, size);
```

#### Shared Memory

- Shared by the threads in a block
- On the chip, so much faster to reach than global memory
- Limited capacity

Declaration and use:

```cpp
__global__ void sharedMemKernel(float someData)  // at most 256 threads per block
{
    __shared__ float sharedData[256];
    sharedData[threadIdx.x] = someData;
    __syncthreads();
    // use the shared data
}
```

#### Register Memory

- Private to each thread
- The fastest memory type
- Limited in number

Example:

```cpp
__global__ void registerKernel()
{
    float localData = 0;  // allocated to a register automatically
    // do the computation
}
```

### Unified Memory

#### One Address Space
Unified Memory lets CPU and GPU code use the same pointer, and the system moves pages between them on demand. With full support, which most Linux systems have, a program can even [allocate more than the GPU memory holds](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html). Windows, WSL (Linux inside Windows) and some Tegra systems (NVIDIA's embedded chips) offer a limited form that cannot. The price of this convenience is page faults, which can become a bottleneck.

#### Prefetching
Prefetching moves pages before the kernel asks for them, so that the kernel does not stop for page faults. The call names its destination with a [`cudaMemLocation`](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html) structure, and older code that passes a plain device number no longer compiles in CUDA 13.5:

```cpp
__global__ void computeKernel(float* data, int n);

void optimizedPrefetch(float* data, int n)  // data from cudaMallocManaged
{
    size_t bytes = n * sizeof(float);

    cudaMemLocation gpu = {};
    gpu.type = cudaMemLocationTypeDevice;
    cudaGetDevice(&gpu.id);
    cudaMemLocation cpu = {};
    cpu.type = cudaMemLocationTypeHost;

    // queue the move to the GPU, the kernel, and the move back
    cudaMemPrefetchAsync(data, bytes, gpu, 0);
    computeKernel<<<(n + 255) / 256, 256>>>(data, n);
    cudaMemPrefetchAsync(data, bytes, cpu, 0);

    cudaDeviceSynchronize();  // wait before the CPU reads the data
}
```

#### Access Patterns
Global memory moves in 32-byte pieces, so a warp is fastest when its threads read neighboring addresses and use every byte of each piece. NVIDIA calls this **coalesced** access. A warp that reads 32 neighboring floats needs 128 bytes, which is four pieces. With a stride of 2 floats the same warp needs eight pieces and wastes half of each ([Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)).

1. **Coalesced access**

```cpp
__global__ void coalescedAccess(float* data)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float value = data[idx];  // coalesced access
}
```

2. **Avoid strided access**

```cpp
__global__ void strideAccess(float* data, int stride)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * stride;
    float value = data[idx];  // may cause uncoalesced access
}
```

### Memory Optimization Tips

#### Alignment
Memory from `cudaMalloc` is already [aligned to at least 256 bytes](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), so no wrapper is needed. Keep the pointer you received, because `cudaFree` takes that one. The alignment you still have to set is on your own struct types:

```cpp
// struct alignment: one 16-byte load can move the whole struct
struct __align__(16) AlignedStruct {
    float x, y, z, w;
};
```

#### Overlapping Tiles
A stencil computes each point from its neighbors, so a tile also needs the border cells beyond it, called the halo. Launch this one with `TILE_SIZE` threads per block:

```cpp
#define TILE_SIZE 256

__global__ void overlappedKernel(const float* in, float* out, int n)
{
    __shared__ float tile[TILE_SIZE + 2];  // one extra cell on each side
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x + 1] = idx < n ? in[idx] : 0.0f;
    
    // the two halo cells
    if (threadIdx.x == 0)
        tile[0] = (idx > 0 && idx <= n) ? in[idx - 1] : 0.0f;
    if (threadIdx.x == blockDim.x - 1)
        tile[threadIdx.x + 2] = idx + 1 < n ? in[idx + 1] : 0.0f;
        
    __syncthreads();
    
    if (idx < n)
        out[idx] = tile[threadIdx.x] + tile[threadIdx.x + 1] + tile[threadIdx.x + 2];
}
```

## Profiling and Optimization

This part looks at the whole program: the host calls, the copies and the kernels on one timeline.

### Profiling with nsys

#### Basic Profiling
[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), run as `nsys`, collects the timeline and CUDA API statistics. I did not run these commands for this post.

```bash
# trace the run and print summary tables
nsys profile --stats=true ./myapp

# choose what to trace
nsys profile --trace=cuda,nvtx,osrt,cublas ./myapp

# name the report file and overwrite an old one
nsys profile --trace=cuda --force-overwrite=true \
             --output=timeline ./myapp

# also record unified memory page faults (adds overhead)
nsys profile --cuda-um-cpu-page-faults=true \
             --cuda-um-gpu-page-faults=true ./myapp
```

#### Reading the Report

With `--stats=true`, a CUDA trace prints three kinds of summary:

1. **CUDA API statistics**: the host calls, such as launches and copies, with their counts and times
2. **CUDA kernel statistics**: the run time of each kernel
3. **Memory operation statistics**: the time spent in copies and memory sets

Each row shows a share of the total time, the total, the number of calls, and the average. Start with the largest share. For the hardware counters inside one kernel, use [Nsight Compute](https://docs.nvidia.com/nsight-compute/).

### Finding Bottlenecks

#### Memory Bottlenecks
Measure the host-to-device copy time first:

```cpp
// an event is a time stamp in the GPU's queue of work
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float milliseconds = 0;
cudaEventElapsedTime(&milliseconds, start, stop);
printf("Memory transfer took %f ms\n", milliseconds);
```

#### Compute Bottlenecks
A kernel that does much arithmetic for each byte it moves is more likely to wait on arithmetic than on memory. This one reads one float and writes one float, 8 bytes in all, and in between runs 100 multiplications and 100 additions. That is 25 floating-point operations for each byte, so arithmetic is the likely limit.

```cpp
__global__ void heavyKernel(float* data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float temp = data[idx];  // 4 bytes read
        for (int i = 0; i < 100; i++)
            temp = temp * temp + temp;
        data[idx] = temp;        // 4 bytes written
    }
}
```

### Optimization Strategies

#### Memory Optimization
Shared memory pays off when values get reused. Here each element is read twice, once by its own thread and once by its neighbor:

```cpp
#define BLOCK_SIZE 256

__global__ void neighborSum(const float* in, float* out, int n)
{
    // launch with BLOCK_SIZE threads per block
    __shared__ float sharedData[BLOCK_SIZE];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // coalesced reads from global memory
    if (idx < n)
        sharedData[threadIdx.x] = in[idx];
    
    __syncthreads();
    
    // the last thread of a block has its neighbor in the next block
    if (idx + 1 < n)
    {
        float next = threadIdx.x + 1 < blockDim.x ? sharedData[threadIdx.x + 1]
                                                  : in[idx + 1];
        out[idx] = sharedData[threadIdx.x] + next;
    }
}
```

#### Compute Optimization
When the loop length is fixed, let the compiler unroll the loop. Here `data` holds 16 rows of `n` floats, and each thread adds up one column:

```cpp
__global__ void columnSum(const float* data, float* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < 16; i++)
            sum += data[idx + i * n];
        
        out[idx] = sum;
    }
}
```

## Streams and Asynchronous Execution

This part is about the queue of work: what may run at the same time and what must wait.

### CUDA Stream Basics

#### Creating and Managing Streams

```cpp
// create several streams
cudaStream_t streams[4];
for(int i = 0; i < 4; i++)
{
    cudaStreamCreate(&streams[i]);
}

// run kernels in different streams (N is a multiple of 4)
for(int i = 0; i < 4; i++)
{
    int offset = i * N/4;
    processKernel<<<blocks, threads, 0, streams[i]>>>(
        d_data + offset, N/4
    );
}

// synchronize and clean up
for(int i = 0; i < 4; i++)
{
    cudaStreamSynchronize(streams[i]);
    cudaStreamDestroy(streams[i]);
}
```

#### Stream Callbacks

`cudaLaunchHostFunc` runs a host function after the earlier work in a stream. Use it instead of the older `cudaStreamAddCallback`, which NVIDIA says is [slated for deprecation](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html). Your function must not call any CUDA API, and it is skipped if an earlier CUDA error broke the program's context (its state on that GPU).

```cpp
void CUDART_CB reportDone(void* userData)
{
    printf("%s finished\n", static_cast<const char*>(userData));
}

// queue it behind the work already in the stream
cudaLaunchHostFunc(stream, reportDone, (void*)"batch 1");
```

### Stream Synchronization

#### Event Synchronization
Events create dependencies across streams:

```cpp
// create the event
cudaEvent_t event;
cudaEventCreate(&event);

// record the event in a stream
cudaEventRecord(event, stream1);

// make other streams wait for the event
cudaStreamWaitEvent(stream2, event);
cudaStreamWaitEvent(stream3, event);

// clean up
cudaEventDestroy(event);
```

#### Stream Priorities
Setting a stream priority:

```cpp
// create a high priority stream
cudaStream_t highPriorityStream;
int lowest, highest;
cudaDeviceGetStreamPriorityRange(&lowest, &highest);
cudaStreamCreateWithPriority(&highPriorityStream, 
                            cudaStreamNonBlocking, 
                            highest);
```

## Advanced Optimization

### Atomic Operations

Use atomic operations when several threads update the same location. Here the threads share a counter of positive values and a running maximum:

```cpp
__global__ void atomicKernel(const int* data, int n, int* positives, int* largest)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        if (data[idx] > 0)
            atomicAdd(positives, 1);
        
        atomicMax(largest, data[idx]);
    }
}
```

## Worked Examples

### N-Body Simulation

Each body pulls on every other body, so the kernel reads old positions, updates velocities and writes new positions into a second buffer. That way no thread reads a position that another has already moved, and the two buffers swap after every step.

```cpp
#include <cstdio>
#include <cstdlib>

#define SOFTENING 0.01f  // keeps close pairs from blowing up
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void stepBodies(const float4* posIn, float4* posOut, float4* vel,
                           float dt, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float4 myPos = posIn[idx];
        float3 acc = make_float3(0.0f, 0.0f, 0.0f);
        
        // compute the gravitational force
        for (int j = 0; j < n; j++)
        {
            float4 other = posIn[j];
            float3 r = make_float3(other.x - myPos.x, other.y - myPos.y,
                                   other.z - myPos.z);
            float distSqr = r.x * r.x + r.y * r.y + r.z * r.z + SOFTENING;
            float invDist = rsqrtf(distSqr);
            float invDist3 = invDist * invDist * invDist / n;  // total mass 1
            
            acc.x += r.x * invDist3;
            acc.y += r.y * invDist3;
            acc.z += r.z * invDist3;
        }
        
        // update the velocity, then the position
        float4 v = vel[idx];
        v.x += acc.x * dt;
        v.y += acc.y * dt;
        v.z += acc.z * dt;
        vel[idx] = v;
        posOut[idx] = make_float4(myPos.x + v.x * dt, myPos.y + v.y * dt,
                                  myPos.z + v.z * dt, 0.0f);
    }
}

int main()
{
    const int nBodies = 30000;
    const int nSteps = 100;
    const float dt = 0.01f;
    const size_t bytes = nBodies * sizeof(float4);
    
    // random start positions, zero velocity
    float4* h_pos = (float4*)malloc(bytes);
    for (int i = 0; i < nBodies; i++)
        h_pos[i] = make_float4(rand() / (float)RAND_MAX,
                               rand() / (float)RAND_MAX,
                               rand() / (float)RAND_MAX, 0.0f);
    
    float4 *d_posIn, *d_posOut, *d_vel;
    CHECK(cudaMalloc(&d_posIn, bytes));
    CHECK(cudaMalloc(&d_posOut, bytes));
    CHECK(cudaMalloc(&d_vel, bytes));
    CHECK(cudaMemset(d_vel, 0, bytes));
    CHECK(cudaMemcpy(d_posIn, h_pos, bytes, cudaMemcpyHostToDevice));
    
    int threadsPerBlock = 256;
    int blocks = (nBodies + threadsPerBlock - 1) / threadsPerBlock;
    
    // time stepping: launches in one stream run in order
    for (int step = 0; step < nSteps; step++)
    {
        stepBodies<<<blocks, threadsPerBlock>>>(d_posIn, d_posOut, d_vel, dt, nBodies);
        CHECK(cudaGetLastError());
        float4* t = d_posIn; d_posIn = d_posOut; d_posOut = t;
    }
    
    CHECK(cudaMemcpy(h_pos, d_posIn, bytes, cudaMemcpyDeviceToHost));
    printf("body 0: %f %f %f\n", h_pos[0].x, h_pos[0].y, h_pos[0].z);
    
    cudaFree(d_posIn);
    cudaFree(d_posOut);
    cudaFree(d_vel);
    free(h_pos);
    return 0;
}
```

### Matrix Multiplication

The matrix multiplication below moves tiles into shared memory before using them. Launch it with `TILE_SIZE` by `TILE_SIZE` threads per block and `N / TILE_SIZE` blocks in each direction. `N` must be a multiple of `TILE_SIZE`. Each thread loads one value of each tile and then reads the values that other threads loaded. Figure 2 shows this for a tile of 4 by 4:

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/cuda/fig_shared_tile.svg" alt="Two tiles of 4 by 4 values, ds_A and ds_B. The thread with ty 1 and tx 2 loads one value of each, at row 1 and column 2. It then reads all of row 1 of ds_A and all of column 2 of ds_B. Other threads load six of those eight values, so it has to wait for them" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> What one thread loads and what it reads in <code>matrixMul</code>.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

```cpp
#define TILE_SIZE 16

__global__ 
void matrixMul(float* A, float* B, float* C, int N)
{
    __shared__ float ds_A[TILE_SIZE][TILE_SIZE];
    __shared__ float ds_B[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;  int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    for(int phase = 0; phase < N/TILE_SIZE; phase++)
    {
        // cooperatively load data into shared memory
        ds_A[ty][tx] = A[row * N + phase * TILE_SIZE + tx];
        ds_B[ty][tx] = B[(phase * TILE_SIZE + ty) * N + col];
        __syncthreads();  // both tiles are complete
        
        // compute the partial product
        for(int k = 0; k < TILE_SIZE; k++)
        {
            sum += ds_A[ty][k] * ds_B[k][tx];
        }
        __syncthreads();  // nobody overwrites a tile still being read
    }
    
    C[row * N + col] = sum;
}
```

## Exercises

1. Which function type qualifier marks a function that the host launches and the device runs, and what must it return?
2. In `kernelFunction<<<gridDim, blockDim, sharedMemBytes, stream>>>(parameters)`, which arguments are optional?
3. A kernel handles N = 1,000,000 elements with 256 threads per block. Compute `gridSize` the way the occupancy example does.
4. Why does `matrixMul` call `__syncthreads()` twice in each phase?
5. Why can `strideAccess` be slower than `coalescedAccess`?
6. The occupancy API returns a block size. How far do you trust it?
7. Where do you start when you suspect a memory bottleneck?

??? success "Answers"
    1. `__global__`. It must return `void`.
    2. `sharedMemBytes` and `stream`.
    3. `gridSize = (N + blockSize - 1) / blockSize = (1,000,000 + 255) / 256 = 3,907` blocks, using integer division. That is 1,000,192 threads, so the kernel needs a bounds check such as `if (idx < N)`.
    4. The first call makes sure both tiles are loaded before any thread reads them. The second keeps a thread from overwriting a tile with the next phase while another still reads it.
    5. Adjacent threads should read adjacent addresses. With a stride, they read apart, which may cause uncoalesced access.
    6. As a candidate. The final choice still comes from measurement.
    7. Time the host-to-device copy with CUDA events.

## References

1. NVIDIA. [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/). The main specification source for the execution model, memory hierarchy, synchronization and kernel launch semantics in this post.
2. NVIDIA Developer. [CUDA Platform for Accelerated Computing](https://developer.nvidia.com/cuda-zone). Source of Figure 1.
3. NVIDIA. [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/). The 32-byte coalescing rule and the alignment guarantee.
