# 3D Gaussian Splatting from scratch with NVIDIA Warp

I wrote a renderer and a trainer in NVIDIA Warp. The renderer takes a scene made of Gaussians and draws it from one camera’s point of view. You can picture each Gaussian as a small, translucent ellipsoid with a color. The repo has a demo that draws just three of them. The Lego example uses the same renderer, but starts with thousands of randomly placed Gaussians and adjusts them to match photos taken from known camera positions. [Project repository](https://github.com/guoriyue/3dgs-warp-scratch)

<figure>
<img src="https://guoriyue.github.io/projects/gaussian-splatting.gif" alt="The Lego scene coming into focus during training" loading="lazy" />
<figcaption>The Lego scene as the trainer adjusts the Gaussians.</figcaption>
</figure>

## From a Gaussian to a patch of pixels

Seen through a camera, a Gaussian makes a soft elliptical patch on the image. Its color shows most strongly at the center and fades toward the edges. The first GPU kernel gives each Gaussian its own thread. Each thread works out where its patch lands, how wide it is, and how far its center is from the camera. At this point, several threads can know that their patches cover the same pixel. We still have to decide how much of each color that pixel will show. [Projection in the renderer](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L243-L382)

I rendered a tiny image to make that overlap easy to follow. It is 32 pixels wide and 16 high, so it fits exactly two of the renderer’s 16 × 16 tiles. A red Gaussian sits in front of a blue one. Both centers land on the same pixel in the right tile. Blue’s patch fits entirely on the right. Red’s is wide enough to reach the left tile too. Once we know that, every pixel on the left can skip blue.

## Why the prefix sum comes before the sort

The renderer needs a list with one entry for every tile a Gaussian reaches. In our example, blue needs one entry and red needs two. If both threads start writing at the beginning of the list, one will overwrite the other.

A **prefix sum** gives each thread a place to start. Take the Gaussians in input order, blue then red, and keep a running total. After blue the total is one. After red it is three. Now we know the whole list needs three slots. Blue gets the first slot. Red skips that one and gets the next two. In this repo a single thread computes the running totals. Once the slots are assigned, the Gaussian threads can fill them in parallel. [Prefix sum](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/utils/wp_utils.py#L46-L60) · [Writing the tile entries](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L527-L558)

## One sort builds both tile lists

The list now reads blue for the right tile, red for the left, and red for the right. A pixel needs them grouped by tile, with the closest Gaussian first. The renderer gives each entry a number that encodes both its tile and its depth. The tile occupies the high bits, so it decides which group the entry belongs to. Within that group, a smaller depth puts a nearer Gaussian first. [How the keys are built](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L544-L557)

Warp sorts these numbers on the GPU with a **radix sort**. Think of sorting numbers by their ones digit, then by their tens digit. On the second pass you keep the order within each bucket, so numbers with the same tens digit are already in ones-digit order. The GPU does this with groups of bits. Threads count how many entries belong in each bucket, which tells them where each bucket starts. Then they can move many entries at once. [Warp’s CUDA sort](https://github.com/NVIDIA/warp/blob/v1.7.0/warp/native/sort.cu#L80-L106)

| Tile | Entries after sorting, nearest first |
|---|---|
| Left | Red |
| Right | Red, blue |

Red appears twice because pixels in either tile may need it. Both entries refer to the same Gaussian. The renderer records where each tile’s entries begin and end, so a pixel can go straight to its own list.

## Blending: one pixel, two Gaussians

Consider the pixel where the red and blue centers overlap. Red is in front and has 50% opacity there. It supplies half the pixel’s color, leaving half for everything behind it. Blue has 40% opacity, so it supplies 40% of that remaining half, or **20% of the whole pixel**. The last 30% comes from the background. With a black background the renderer gives RGB **(0.5, 0, 0.2)**.

Now put blue in front. It gets its full 40% first. Red gets half of the remaining 60%, or 30%. The pixel is visibly bluer even though neither Gaussian changed color or opacity. This is why the renderer sorts by depth before blending.

This last kernel gives each **pixel** its own thread. All 256 pixels in the right tile can work at the same time. They read the same two names in the same order, but a pixel near the edge of the red patch sees less red than the pixel at its center. Each thread keeps its own running color and remaining visibility as it walks the list. [Pixel blending](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L404-L515)

## How the Lego scene learns from a photo

For each training step, the renderer draws the scene from one of the dataset cameras. The trainer compares that image with the photo, channel by channel. Suppose our example pixel needs more blue. We already know that only 20% of blue’s color reaches that pixel. If we brighten the blue Gaussian a little, the pixel brightens by one fifth of that change. That relationship is a **gradient**. [Training loop](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/train.py#L920-L979)

The same Gaussian may also affect hundreds of other pixels. Each pixel’s thread works backward through its tile list and contributes to the gradient for every Gaussian it used. An **atomic add** lets threads add to the same Gaussian’s total without losing an update. The trainer uses those totals to adjust color, opacity, position, scale, and rotation before rendering another view. Where the scene needs more detail, the trainer can clone a small Gaussian or split a large one. It also removes Gaussians whose opacity falls too low. [Backward pass](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/backward.py#L608-L706) · [Parameter updates](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/optimizer.py)

The rendering and gradient calculations follow the original 3D Gaussian Splatting implementation. The rules for adding and removing Gaussians draw on Gaussian Splatting Lightning. [Original paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Reference renderer](https://github.com/graphdeco-inria/gaussian-splatting) · [Gaussian Splatting Lightning](https://github.com/yzslab/gaussian-splatting-lightning)
