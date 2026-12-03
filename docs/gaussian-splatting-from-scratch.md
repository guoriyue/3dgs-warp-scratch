# 3D Gaussian Splatting from scratch with NVIDIA Warp

I wrote two scripts that use the same renderer. `python render.py` draws three Gaussians side by side and saves `example_render.png`. `python train.py` uses that renderer to fit the Lego scene from photographs. The trainer starts with random 3D points, picks a camera, and adjusts the points to reduce the error between the render and that camera’s photo. [Repository and setup](https://github.com/guoriyue/3dgs-warp-scratch) · [Three-point demo](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/render.py#L85-L137) · [Training loop](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/train.py#L920-L979)

<figure>
<img src="https://guoriyue.github.io/projects/gaussian-splatting.gif" alt="The Lego scene coming into focus as its Gaussians are trained" loading="lazy" />
<figcaption>Training on the Lego scene.</figcaption>
</figure>

Start reading `forward.py` at `render_gaussians`. That Python function launches the Warp kernels and passes arrays between them. The first kernel assigns a thread to each **Gaussian**. The last rendering kernel assigns a thread to each **pixel**. The prefix sum and sort in between build the list of Gaussians each pixel needs. [Kernel launches in forward.py](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L717-L863)

## What one Gaussian writes

A Gaussian stores a 3D center, three scales, a rotation, an opacity, and color coefficients. In `wp_preprocess`, thread `i` projects center `i` to a pixel coordinate and saves its camera-space depth. It also projects the 3D shape to an ellipse. The inverse of that ellipse’s covariance, called the *conic* in the code, tells us how quickly opacity falls off as we move away from the center. The thread evaluates the color coefficients once for this viewing direction. Every pixel that sees this Gaussian can reuse that RGB value. [Projection and color in wp_preprocess](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L243-L382)

I ran a small scene through the renderer to see the arrays it produces. The image is 32 × 16 pixels, so it has two 16 × 16 tiles side by side. Both Gaussians project to pixel `(20, 8)` in the right tile. The red one is wide enough to reach across the tile boundary at `x = 16`.

| Gaussian ID | Color | Depth | Screen radius | Tiles in its bounding box |
|---|---|---:|---:|---|
| 0 | Blue | 4 | 3 pixels | 1 |
| 1 | Red | 2 | 7 pixels | 0 and 1 |

## Why the prefix sum comes before the sort

Blue needs one entry in the tile list. Red needs two. To write in parallel, the two threads first need to know which slots they own.

`wp_preprocess` writes the counts `tiles_touched = [1, 2]`. Their **inclusive prefix sum** is `point_offsets = [1, 3]`. Each number is the end of a Gaussian’s slice. Blue writes slot 0. Red starts at blue’s end and writes slots 1 and 2. The last offset, 3, tells Python how many entries to allocate.

The scan itself is serial in this repo. `wp_prefix_sum` launches with `dim=1`, and one thread walks the counts. A parallel scan could split the counts into chunks, scan each chunk independently, then add the total of all earlier chunks to each result. Here, Python reads the last offset with `.item()` before allocating the arrays. Then `wp_duplicate_with_keys` launches one thread per Gaussian. Each thread fills its own slice with a key and a Gaussian ID for every tile it touches. The two red entries both refer to the same parameters. [Prefix-sum loop](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/utils/wp_utils.py#L46-L60) · [Allocation and launch](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L753-L788)

## One sort builds both tile lists

Each key is a 64-bit integer. The upper 32 bits hold the tile ID. The lower 32 bits hold the bit pattern of the Gaussian center’s depth. The visible centers have positive depths, so their float bit patterns sort in the same order as the depths. Sorting the whole array once groups entries by tile and puts the nearest Gaussian first within each group.

| Slot | Before sort · (tile, depth) → ID | After sort · (tile, depth) → ID |
|---:|---|---|
| 0 | (1, 4) → blue | (0, 2) → red |
| 1 | (0, 2) → red | (1, 2) → red |
| 2 | (1, 2) → red | (1, 4) → blue |

`wp.utils.radix_sort_pairs` moves each ID along with its key. On CUDA, Warp calls CUB’s radix sort. Each radix pass groups keys using a few bits. Threads count how many keys fall in each bucket and use prefix sums of those counts to find the write positions. They move the pairs into place, preserving order within a bucket. Successive passes from low bits to high bits produce the order above. [Key packing](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L527-L558) · [Warp’s CUDA sort](https://github.com/NVIDIA/warp/blob/v1.7.0/warp/native/sort.cu#L80-L106)

The sorted ID array is now `point_list = [1, 1, 0]`. In `wp_identify_tile_ranges`, one thread per sorted entry compares its tile ID with its neighbor’s. Slot 1 is where the tile changes, so it ends tile 0’s slice and starts tile 1’s. A pixel in the left tile reads `point_list[0:1]`, just red. A pixel in the right tile reads `point_list[1:3]`, red then blue. [Range kernel](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L560-L586)

## Blending: one pixel, two Gaussians

Take pixel `(20, 8)`. In `wp_render_gaussians`, its thread gets tile coordinates `(1, 0)` and local coordinates `(4, 8)` from `wp.tid()`. All 256 pixels in this tile read the same list, red then blue. Each thread evaluates the ellipses at its own pixel and writes its own RGB result. Within a pixel, the loop runs in depth order because each layer changes how much of the next layer shows through.

At this pixel we land exactly on both centers, so the Gaussian falloff is 1. I set red’s opacity to 0.5 and blue’s to 0.4. Start with black and let `T = 1` be the fraction of the background still visible.

| Layer | Color added at this pixel | T left |
|---|---|---:|
| Red | `1.0 × 0.5 = 0.5` red | 0.5 |
| Blue | `0.5 × 0.4 = 0.2` blue | 0.3 |
| Black background | `0.3 × black = 0` | |

The renderer returned **RGB (0.5, 0, 0.2)**. Blue contributes 0.2 because half the pixel is already covered. If blue were in front, the same opacities would give (0.3, 0, 0.4).

Away from the center, each thread computes `alpha = min(0.99, opacity × exp(−½ dᵀ Q d))`, where `d` is the pixel’s offset from the center and `Q` is the conic. Here’s the loop in pseudocode. The early exit happens *before* adding the candidate that would push `T` below the cutoff. [Pixel kernel](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L404-L515)

```python
rgb = vec3(0.0, 0.0, 0.0)
T = 1.0
for gaussian_id in point_list[start:end]:
    alpha = alpha_at_pixel(gaussian_id, x, y)
    if alpha < 1 / 255:
        continue
    next_T = T * (1 - alpha)
    if next_T < 0.0001:
        break
    rgb += T * alpha * color[gaussian_id]
    T = next_T
image[y, x] = rgb + T * background
```

<details>
<summary>Run the two-tile example from the repo root</summary>

```python
import numpy as np
from forward import SH_C0, render_gaussians

# Identity view, 90-degree field of view, clip-space w = camera-space z.
projection = np.eye(4, dtype=np.float32)
projection[2, 3], projection[3, 3] = 1, 0
sh = np.zeros((2, 16, 3), dtype=np.float32)
sh[:, 0] = (np.array([[0, 0, 1], [1, 0, 0]]) - 0.5) / SH_C0

image, _, buffers = render_gaussians(
    means3D=np.array([[1.125, 0.25, 4], [0.5625, 0.125, 2]], dtype=np.float32),
    scales=np.array([[0.07] * 3, [0.25] * 3], dtype=np.float32),
    rotations=np.array([[0, 0, 0, 1]] * 2, dtype=np.float32),
    opacity=np.array([0.4, 0.5], dtype=np.float32), sh=sh, degree=0,
    viewmatrix=np.eye(4, dtype=np.float32), projmatrix=projection,
    campos=[0, 0, 0], background=[0, 0, 0], tan_fovx=1.0, tan_fovy=1.0,
    image_width=32, image_height=16,
)

for name in ("point_offsets", "ranges", "point_list"):
    print(name, buffers[name].numpy().tolist())
print(image.numpy()[8, 20])  # [0.5, 0.0, 0.2]
```

</details>

## Where the gradients go

During Lego training, `loss.py` sums the absolute RGB differences from the target photo and divides by the number of color samples. The backward pixel kernel reuses the tile list, the final `T`, and the position of the last accepted entry. It walks the list in reverse. For our blue Gaussian, dividing the final `0.3` by `1 − 0.4` recovers the `0.5` visibility it had on the way in. Its color gradient from this pixel is therefore `0.5 × 0.4 = 0.2` times the incoming RGB gradient. [L1 loss](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/loss.py#L148-L176) · [Backward pixel loop](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/backward.py#L608-L706)

Other pixels also saw blue. Their threads use `wp.atomic_add` to sum their contributions into the same Gaussian’s gradient. That shared write is where atomics matter. In the forward pass, each pixel thread had its own RGB accumulator. The remaining backward kernels carry these gradients through projection and shading, and Adam updates the Gaussian parameters. Periodically the trainer clones small Gaussians or splits large ones where gradients are high, and prunes ones with low opacity. [Optimizer and densification](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/optimizer.py)

The renderer and its backward pass follow the original 3DGS implementation. The clone, split, and prune code draws on Gaussian Splatting Lightning. [Original 3DGS paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Reference renderer](https://github.com/graphdeco-inria/gaussian-splatting) · [Gaussian Splatting Lightning](https://github.com/yzslab/gaussian-splatting-lightning)
