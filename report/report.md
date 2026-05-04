# Performance Analysis of The Laplacian Pyramid Blending Algorithm
## 1. Problem Description

We are interested in smoothly blending two input images into a single composite, such that:

- Each image dominates in its designated region according to some given pixel mask.
- The transition between regions is smooth, without sharp edges or ghosts.
- Fine details are preserved where appropriate.

Of course, a naïve approach is to simply interpolate the two images at the pixel level using a hard or soft mask:

$$
I_{\text{blend}}(x, y) = M(x, y)\,I_A(x, y) + (1 - M(x, y))\,I_B(x, y)
$$

where $M$ is a binary or smooth mask. However:

- Hard masks ($M \in \{0,1\}$) produce visible seams at the boundaries.
- Smooth masks can cause ghosting when large-scale intensities differ. Thus, one has to customize the interpolation constants according to given images.

To address this, we use an algorithm called **Laplacian pyramid blending** introduced by Burt and Adelson [1] in the 1980s, which merges the images scale by scale down a pyramid of resolutions, then do reconstrution to retrieve the blended image. Aside from image blending, many other image processing applications are derived from this algorithm, such as HDR tone mapping [2] and detail enhancement [3].

---

## 2. Methodology
### 2.1 The Laplacian Pyramid Framework

A **Gaussian pyramid** is a multiscale representation of an image obtained by repeated low-pass filtering and downsampling:

$G_0$ is the original image. For each level $k$:

$$
G_{k+1} = \text{Downsample}(\text{Blur}(G_k))
$$

where `Blur` is typically a Gaussian-like convolution and `Downsample` reduces resolution (e.g., by factor 2 in each dimension).

Each level $G_k$ is a smoother, lower-resolution version of the image. An example image is shown below.

![Gaussian Pyramid Example](./images/gs_pyramid_pic.png)

*This an example of Gaussian Pyramid downsampling on an image.*

A **Laplacian pyramid** is a separate pyramid that captures the *details lost* between Gaussian levels, so downsampled image can rely on to reconstruct back to the original with minimal loss. For each level $k$:

Upsample $G_{k+1}$ back to the resolution of $G_k$ using interpolation and low-pass filtering:

![](./images/formula_patch1.png)

Define the Laplacian level as the pixel difference:

$$
L_k = G_k - \tilde{G}_{k+1}
$$

So the Laplacian pyramid is the set

$$
\{L_0, L_1, \dots, L_{K-1}, G_K\}
$$

where $L_k$ are images of lost detail and $G_K$ is the coarsest Gaussian image, or the top image of the gaussian pyramid. Below is an example of the Laplacian pyramid of the same image.

![Gaussian Pyramid Example](./images/lp_pyramid_pic.png)
*This an example of Laplacian Pyramid on the same image.*

**The Reconstruction Process** proceeds from coarse to fine:

Start with $\hat{G}_K = G_K$. For $k = K-1, \dots, 0$:

![](./images/formula_patch2.png)

The reconstructed original is $\hat{G}_0$.

With appropriate filters, a **perfect reconstruction** (up to rounding) of the original image can be retrieved.


**Low-pass filtering (blur)** is implemented via discrete convolution:

$$
(I * K)(x, y) = \sum_{k_y} \sum_{k_x} I(x - k_x, y - k_y)\,K(k_x, k_y)
$$

  with a kernel $K$ that approximates a Gaussian. Conceptually, each output pixel is a weighted average of its neighbors, which attenuates high-frequency content (edges, noise) and keeps smooth structures.

**Downsampling** happens after low-pass filtering. It reduces the image resolution. We simply decimate by 2 in each dimension (keep every second pixel after blurring):

$$
G_{\text{next}}(x, y) = G(2x,\; 2y)
$$


**Upsampling** for reconstruction or for predicting finer levels uses:

We expand of the grid by by copying each coarse pixel into a 2×2 block. Define an expanded image \(U\), this corresponds to: 

$$
U(y, x) = G_{\text{coarse}}\!\left(\left\lfloor \frac{y}{2} \right\rfloor,
                                     \left\lfloor \frac{x}{2} \right\rfloor\right),
$$


We perform low-pass filtering to interpolate values smoothly between existing samples. Here, we blur the image with the same gaussian low-pass filter through convolution.

![](./images/formula_patch3.png)

This interpolation step ensures that coarse-level content contributes a smooth, slowly varying component when lifted back to finer resolutions. When combined with the Laplacian details, this yields a sharp reconstruction.

---

### 2.2 Adding a Mask

To blend two images $I_A$ and $I_B$ using a spatial mask $M$:

Build **Laplacian pyramids** for both images:

$$
\{L^A_0, \dots, L^A_{K-1}, G^A_K\}, \quad
\{L^B_0, \dots, L^B_{K-1}, G^B_K\}
$$

Build a **Gaussian pyramid of the mask**:

$$
M_0 = M,\quad M_{k+1} = \text{Downsample}(\text{Blur}(M_k))
$$

At coarse levels, $M_k$ becomes increasingly smooth, producing gradual transitions between 1 and 0 near the boundary.

Blend at each pyramid level using the corresponding mask level:

$$
L^{\text{blend}}_k = M_k \cdot L^A_k + (1 - M_k) \cdot L^B_k,
$$

$$
G^{\text{blend}}_K = M_K \cdot G^A_K + (1 - M_K) \cdot G^B_K.
$$

Reconstruct the final blended image from the blended Laplacian pyramid:

$$
\hat{G}^{\text{blend}}_K = G^{\text{blend}}_K,
$$

![](./images/formula_patch4.png)

Because the **mask itself is low-pass filtered at coarse levels**, large-scale content from $I_A$ and $I_B$ is smoothly interpolated over a very wide boundary region. At finer levels, the mask becomes sharper, so fine details transition more abruptly. This multiscale blending yields a visually seamless composite:

- Coarse structures (illumination, large shapes) vary gradually across the boundary.
- Fine details (edges, textures) remain sharp and localized. 

Below is an example of mask blending of an apple and an orange in RGB.

![Laplacian Pyramid Example](./images/blending_pyrs.png)
*This an example of Laplacian Pyramid on two images, top is an apple and lower is an orange.*

![Laplacian Pyramid Example](./images/blending_pyrs_mask.png)
*This an example of applying the Gaussian Pyramid on the mask.*

Raw Binary Masking             |  Laplacian Blending
:-------------------------:|:-------------------------:
<img src="./images/apple_orange_mask_8levels.jpg" width="200">| <img src="./images/apple_orange_laplacian_8levels.jpg" width="200">

*This an example of Laplacian Pyramid on an apple and orange compared to applying raw mask.*

---

## 3. Serial Implementation

By implementing according the methadology above, the serial implmentation can:

1. Take the input of 2 images in PGM format of the same size, apply a simple left & right filter to blend them together.

2. Take the input of a dimensionality $H \times W$, synthetically generate 2 images of deterministic gradient, then blend them.

Additionally, a `--nowrite` flag can be activated to avoid writing output when timing the computation.

The full implementation of the serial pipeline allows the blending of 2 images.

Orange             |Apple            | Orange/Apple             |  Apple/Orange| 
:-------------------------:|:-------------------------:| :-------------------------:|:-------------------------:
<img src="./images/fore_pyramid.png"  width="200"> | <img src="./images/back_pyramid.png"  width="200"> | <img src="./images/blended_serial.png"  width="200"> | <img src="./images/blended_serial-_1_.png"  width="200">

*These are the blended results from the serial code.*

Img_A             |  Img_B | Blended |
:-------------------------:|:-------------------------:|:-------------------------:
<img src="./images/test_512x512_A.png"  width="200">| <img src="./images/test_512x512_B.png"  width="200">|<img src="./images/test_512x512_serial_out.png"  width="200">

*These are the synthetic generated results from the serial code.*

The tested serial runtime results are as follows:

| Image Size (N×N) | Runtime (ms) |
|------------------|--------------|
| 256 × 256        | 19.21850     |
| 512 × 512        | 77.00666     |
| 1024 × 1024      | 309.98780    |
| 2048 × 2048      | 1246.72400   |

After drawing a loglog plot, we find that the serial runtime grows $O(N^2)$ with image side length, which is linearly with number of pixels.

![](./images/serial_runtime.png)

This makes sense since during 2D convolution, downsampling and upsampling, we loop over H and W.

After running VTune on the serial implementation on the cluster, we find that around 80~90% of the runtime is taken up by performing 2D convolution.

In particular, the result report ran from size 2048x2048 is as follows:

```cpp
Top Hotspots
Function                                                                                                                       Module           CPU Time  % of CPU Time(%)
-----------------------------------------------------------------------------------------------------------------------------  ---------------  --------  ----------------
convolve2D                                                                                                                     lp_blend_serial    1.060s             83.5%
std::vector<std::vector<float, std::allocator<float>>, std::allocator<std::vector<float, std::allocator<float>>>>::assign      lp_blend_serial    0.040s              3.2%
std::vector<std::vector<float, std::allocator<float>>, std::allocator<std::vector<float, std::allocator<float>>>>::operator[]  lp_blend_serial    0.030s              2.4%
std::vector<std::vector<float, std::allocator<float>>, std::allocator<std::vector<float, std::allocator<float>>>>::assign      lp_blend_serial    0.020s              1.6%
std::vector<std::vector<float, std::allocator<float>>, std::allocator<std::vector<float, std::allocator<float>>>>::vector      lp_blend_serial    0.020s              1.6%
[Others]                                                                                                                       N/A                0.100s              7.9%
```


Thus, we find that the core operation in building and reconstructing pyramids is 2D convolution.

For an image of size $H \times W$ and a kernel of size $k_H \times k_W$ with center $(k_c^y, k_c^x)$, the straightforward serial implementation is:

```cpp
for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
        float sum = 0.0f;
        for (int ky = 0; ky < kH; ++ky) {
            for (int kx = 0; kx < kW; ++kx) {
                int iy = y + (ky - k_cy);
                int ix = x + (kx - k_cx);
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                    sum += input[iy][ix] * kernel[ky][kx];
                }
            }
        }
        output[y][x] = sum;
    }
}
```

This direct method is simple and general, and it serves as the basis for both:

- Applying the low-pass filter during pyramid construction and reconstruction.
- Implementing the blur operations involved in Gaussian and mask pyramids.

Focusing on this part, further optimizations are applied to make this step efficient, especially for large images and deep pyramids.

## 3. HPC Trials and Implementations

### 3.1 OpenMP

To accelerate the 2D convolution used throughout the Laplacian pyramid, we parallelize over the image domain with OpenMP. 

**Changes:**

1. We added a large omp Parallel region around the function, so the threads are only spawned and synchronized once per call, then we used for parallel inside to parallelize the loops.
2. We splited the large loop into two, one no-wait loop that computed in-bounds convolution, and one that computes outbound convolution with if checks.
3. We added a simd reduction for the inbound summation for convolution.

**Thread safety and memory access**

   - Each thread writes to a distinct set of output pixels; no two threads ever write to the same `(y, x)` location, so there are no write–write races.
   - The input image and kernel are read-only, so they can be safely shared among threads without synchronization.
   - Static scheduling is used because the work per pixel is uniform: each convolution has the same cost regardless of its position in the image.

The full code is as follows:

```cpp

#pragma omp parallel
{
    // ---------- 1) Fast interior region: no bounds checks ----------
    int y0 = kCy;
    int y1 = H - (kH - kCy - 1);
    int x0 = kCx;
    int x1 = W - (kW - kCx - 1);

    #pragma omp for schedule(static) nowait
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            float sum = 0.0f;
            // iy, ix guaranteed in-bounds here
            for (int ky = 0; ky < kH; ++ky) {
                int iy = y + (ky - kCy);
                const float* in_row = &input[iy][x - kCx];
                const float* k_row  = &kernel[ky][0];

                #pragma omp simd reduction(+:sum)
                for (int kx = 0; kx < kW; ++kx) {
                    sum += in_row[kx] * k_row[kx];
                }
            }
            output[y][x] = sum;
        }
    }

    // ---------- 2) Border region: with bounds checks ----------
    #pragma omp for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (y >= y0 && y < y1 && x >= x0 && x < x1)
                continue;   // interior already done

            float sum = 0.0f;
            for (int ky = 0; ky < kH; ++ky) {
                int iy = y + (ky - kCy);
                if (iy < 0 || iy >= H) continue;

                for (int kx = 0; kx < kW; ++kx) {
                    int ix = x + (kx - kCx);
                    if (ix < 0 || ix >= W) continue;

                    sum += input[iy][ix] * kernel[ky][kx];
                }
            }
            output[y][x] = sum;
        }
    }
}

```
The result Runtime on the compute cluster is as follows:

| Image Size (HxW) | 1 Thread  | 2 Threads | 4 Threads | 8 Threads | 16 Threads |
|------------------|-----------|-----------|-----------|-----------|------------|
| 256 × 256        | 21.16572  | 11.94818  | 7.27347   | 5.12513   | 10.74949   |
| 512 × 512        | 82.42712  | 45.94466  | 28.25154  | 19.03650  | 24.97880   |
| 1024 × 256       | 54.38854  | 32.18686  | 21.86114  | 16.36958  | 34.85918   |
| 1024 × 512       | 107.61520 | 64.76800  | 44.29748  | 32.50738  | 69.58306   |
| 1024 × 1024      | 217.22320 | 130.24320 | 85.34488  | 64.95182  | 105.13254  |
| 1024 × 2048      | 440.41820 | 262.41480 | 175.12660 | 131.63840 | 176.39720  |
| 2048 × 2048      | 1323.79200| 729.31300 | 429.96900 | 296.69700 | 294.82660  |

**Strong and Weak Scaling**

We test performance by first plotting strong and weak scaling on the timing of the algorithms.

We test strong scaling by fixing one size, in this case 2048x2048, and graph runtime and speedup (compared to the serial runtime) to see if the speedup increase linearly with the number of threads.

![](./images/strong_runtime.png)
![](./images/strong_speedup.png)

We notice that the speedup relative the number of threads peaks at 8 threads, hitting about 4.6~4.7x, then thread overhead dominates in the case of 16 threads, making performance drop.

We then see the behavior of weak scaling. By a log-log plot, we see that runtime grows a slighly bit relative to scaling both data and threads.

![](./images/weak.png)

This can be due to thread creation overhead, scheduling and waiting time increase. 

Running Vtune again on the same size (2048x2048) and with 8 threads, we find that overall, cpu runtime percentage in convolution has significantly decreased. Even though the wait barrier seems a high hot-spot, the overall speedup of more than 4.5x makes the barrier lighter than it seems. 

```cpp
Top Hotspots
Function                                                                                                                                                                                                                                                              Module        CPU Time  % of CPU Time(%)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------  ------------  --------  ----------------
gomp_simple_barrier_wait                                                                                                                                                                                                                                              libgomp.so.1    0.490s             43.4%
convolve2D._omp_fn.0                                                                                                                                                                                                                                                  lp_blend_omp    0.390s             34.5%
std::vector<std::vector<float, std::allocator<float>>, std::allocator<std::vector<float, std::allocator<float>>>>::_M_fill_assign                                                                                                                                     lp_blend_omp    0.070s              6.2%
std::__do_uninit_copy<__gnu_cxx::__normal_iterator<std::vector<float, std::allocator<float>> const*, std::vector<std::vector<float, std::allocator<float>>, std::allocator<std::vector<float, std::allocator<float>>>>>, std::vector<float, std::allocator<float>>*>  lp_blend_omp    0.050s              4.4%
gomp_team_barrier_wait_end                                                                                                                                                                                                                                            libgomp.so.1    0.040s              3.5%
[Others]                                                                                                                                                                                                                                                              N/A             0.090s              8.0%

```

### 3.2 MPI

We try implementing MPI division on gaussian blurring, which is essentially 2D convolution, while offloading the rest of building the pyramid to rank 0. In terms of 2D convolution, what we did is as follows:

1. We divided the image in terms of rows for proccesses to work on.
2. For each row, we do convolution on the individual rows. In the process, we also compute on the dependent intermediate values on the boundary between processes, which we call halos.
3. After computing halos, processes exchange halos from above and below.
4. After that, processes apply halos on their boundary rows to get the final value.

We tested on 4 ranks. Unfortunately, the runtime of MPI only decrease a slight bit compared to serial only when the image size is larger, and is nowhere near getting ideal speedup for spawning multiple processes. The result in a table is as follows:

| Image Size (N×N) | MPI Runtime (ms) | Serial Runtime |
|------------------|---------|-------------------------|
| 256 × 256        | 25.80544       |19.21850                  |
| 512 × 512        | 77.51308       | 77.00666                 |
| 1024 × 1024      | 294.48740      | 309.98780                  |
| 2048 × 2048      | 1186.42400     | 1246.72400                  |


Moreover, we also notice that when dividing smaller images over multiple processes, the computation error goes up a bit due to boundary communication and rounding errors, which makes this technique worth less.

We think the likely reason for this is as follows:

1. Overhead for spawning and scheduling processes is higher than threads.
2. Communication overhead is also high per convolution process. For threads that share memory on the process, there is significantly less overhead for transfering data.
3. Typical image sizes we are concerned about is not that large for the tradeoff to appear. If we are concerned about convolving a large amount of images, MPI might work better.

### 3.3 Cuda Python

We implemented a simple baseline kernel for the 2D convolution process using python Cuda. 

We tried to implement a more advanced shared‑memory tiled kernel, but due to correctness issues and limited time, we reverted to the simpler per‑pixel kernel, which matches the serial implementation and is sufficient for our problem sizes.

Here, we simply parallelize the 2D convolution by pixel. For each pixel, we read the images and the kernel from memory, skip out-of-bound cases, and compute the value on that pixel.
 
 ```cpp
 @cuda.jit
def gaussian5x5_kernel(input_img, output_img, height, width, kernel):
    y, x = cuda.grid(2)
    if y < height and x < width:
        acc = 0.0
        for ky in range(5):
            iy = y + ky - 2
            if 0 <= iy < height:
                for kx in range(5):
                    ix = x + kx - 2
                    if 0 <= ix < width:
                        acc += input_img[iy, ix] * kernel[ky, kx]
        output_img[y, x] = acc
 ```
Even though this kernel is very basic, on larger images, it runs faster than the best case for OpenMP, likely because of the specialization of GPU on parallel computing. Here are the results in a table:

| Image Size (N×N) | CUDA Runtime (ms) | OpenMP Runtime (ms, 8 threads) |
|------------------|-------------------|---------------------------------|
| 256 × 256        | 14.98860          | 4.81278                         |
| 512 × 512        | 26.07940          | 17.31680                        |
| 1024 × 1024      | 58.93940          | 66.24144                        |
| 2048 × 2048      | 163.95080         | 263.44520                       |

By looking at the graphs below, we see more clearly:

![](./images/omp_vs_cuda_rt.png)
![](./images/omp_vs_cuda_speedup.png)

When images are small, parallelism by OpenMP is more effective at bringing speedup. However, while openMP is capped at about 4.6~4.7x as stated before, when images are large, a basic cuda kernel can boost speedup to 8x, and likely not capped by only 8x.


### 3.4 Additional (Pytorch)

We additionally tried the Pytorch library on the cluster GPUs. Given well-implemented library, 2D convolution is an easy one-liner for a 5x5 blurring kernel:

```cpp
padding = 2
y = F.conv2d(x, kernel, padding=padding)
```
Apparently, since our cuda kernel is extremely basic, we expect PyTorch library to out-perform our Cuda implementation. The result are shown below in a table.

| Image Size (N×N) | CUDA Runtime (ms) | PyTorch Runtime (ms) |
|------------------|-------------------|----------------------|
| 256 × 256        | 14.98860          | 10.06560             |
| 512 × 512        | 26.07940          | 12.63180             |
| 1024 × 1024      | 58.93940          | 18.14400             |
| 2048 × 2048      | 163.95080         | 29.08040             |

We see that even in smaller images, PyTorch outperforms our baseline Cuda by a small bit. For larger images, PyTorch only grows very slightly in terms of runtime.

### Conclusions

We present the runtime and speedup figures for all our implementations below:

![](./images/runtime_all.png)
![](./images/speedup_all.png)

We can draw several conclusions:

1. For our specific concerned problem size and nature, in terms of CPU, OpenMP is the most worthy parallelization technique. MPI may perform better in larger data sizes or better suited problems, but the effort and overhead here is not worth it.

2. For an extremely baseline cuda implementation, when on larger images, still out-performs our best OpenMP code for 8 threads in terms of runtime. This means that GPU does grant a lot of hardware benefits for parallel computing needs.

3. PyTorch is the fastest of them all, reaching up to 40x speedup compared to serial code. This does prove the effort of careful library engineering with good GPU hardware can grant a lot of performance boosts.

## Correctness Testing and Timing Technique

For each of the methods except serial code, which we tested graphically, we implemented correctness testing that compares blended output to serial code numerically for a small (64x64) image, and a large (512x512) image with a given tolerance. 

To improve robustness of timing, we do several things:

1. For each slurm run, we do correctness testing before the runtime test, which can also serve as warm-up for the node. 

2. For cuda and PyTorch, before timing, we also do a small 16x16 pyramid blend so that starting overhead of GPU and library is not taken into account.

3. For each case, we run 5 times. In all the graphs and tables, we take the mean of 5 runs to perform data analysis.

## References

[1] Burt, P. J., & Adelson, E. H. (1987). The Laplacian pyramid as a compact image code. In Readings in computer vision (pp. 671-679). Morgan Kaufmann.

[2] Paris, S., Hasinoff, S. W., & Kautz, J. (2011). Local Laplacian filters: Edge-aware image processing with a Laplacian pyramid. ACM Trans. Graph., 30(4), 68.

[3] Mertens, T., Kautz, J., & Van Reeth, F. (2007, October). Exposure fusion. In 15th Pacific Conference on Computer Graphics and Applications (PG'07) (pp. 382-390). IEEE.