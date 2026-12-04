# 3D Gaussian Splatting from scratch with NVIDIA Warp

The Lego model below started as thousands of little blobs scattered in 3D. Each blob is a Gaussian. It has a color and a soft edge, and you can stretch it, turn it, or move it around.

I wrote a renderer in NVIDIA Warp to draw those blobs. The simplest demo in the repo draws just three. The Lego demo uses the same renderer, then adjusts the blobs until the picture looks like a photo taken from the same angle. [Project repository](https://github.com/guoriyue/3dgs-warp-scratch)

<figure>
<img src="https://guoriyue.github.io/projects/gaussian-splatting.gif" alt="A cloud of Gaussians taking the shape of the Lego model during training" loading="lazy" />
<figcaption>The Lego scene during training.</figcaption>
</figure>

## Where does each blob land?

The scene is made of 3D Gaussians. The grid is on the camera image. Move the camera and the blobs stay in place, but their projections can move from one tile to another.

I rendered two blobs on the same line of sight. Both centers land at pixel (20, 8), with red in front of blue.

<figure id="gaussian-tile-chart">
<a href="https://guoriyue.github.io/projects/gaussian-projection-tiles.png"><img src="https://guoriyue.github.io/projects/gaussian-projection-tiles.png" width="610" alt="Two 3D Gaussians project onto two screen tiles. Blue needs one entry and red needs two. The running totals are 1 and 3, so blue writes slot 0 and red writes slots 1 and 2. After sorting, the left tile draws red and the right tile draws red, then blue." loading="lazy" /></a>
<figcaption>The outlines show which tiles the renderer needs to check. Inside each outline, the color fades away from the center.</figcaption>
</figure>

The GPU starts by giving each blob its own thread. Each thread finds where its oval falls on the image and which 16-by-16-pixel tiles it reaches. My test image has just two tiles, side by side. Blue fits on the right. Red is wider and reaches into both. That means every pixel on the left can skip blue entirely. [How the renderer finds the tiles](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L243-L382)

## How do two threads share a list?

We need one entry for each tile a blob touches. Blue needs one entry. Red needs two. Before their threads write to the list, they need to know which spaces are theirs.

Count blue first and the total is one. Count red as well and the total is three. That running total is called a **prefix sum**. Blue gets the first slot. Red skips that slot and takes the next two. In this repo, one thread does the counting. After that, both threads can write at the same time without overwriting each other. [The running count](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/utils/wp_utils.py#L46-L60) · [Filling the list](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L527-L558)

## Which color comes first?

Each entry records which tile the blob touches and how far its center sits in front of the camera. The renderer packs them into one number so that sorting puts entries from the same tile together, closest blob first.

The GPU uses a **radix sort**. Think of sorting two-digit numbers. Group them by their ones digit, then by their tens digit. Keep the order inside each new group and 21 will come before 24. The GPU does this with groups of bits. It counts how many entries go in each group so many threads can move them into place at once. [How the renderer builds the sort key](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L544-L557) · [Warp’s GPU sort](https://github.com/NVIDIA/warp/blob/v1.7.0/warp/native/sort.cu#L80-L106)

After the sort, the left tile has just red. The right tile has red first, then blue. Every pixel in a tile can use that same list.

## Blending: one pixel, two Gaussians

Look at the pixel where the centers meet. Red is in front and lets half the light through. Behind it, blue is 40% opaque. How much blue do we see? Just 40% of the half that gets through red. **That makes the pixel 50% red, 20% blue, and 30% background.**

Now put blue in front. We see all 40% of its blue. Red gets half of the remaining 60%, so its share drops to 30%. That’s why the drawing order matters.

At this stage, each GPU thread draws one pixel. Neighboring pixels can work at the same time. Within a single pixel, the thread goes through the blobs from front to back. Near the soft edge of the red oval, it adds less red and lets more of whatever’s behind it show through. [How a pixel gets its color](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/forward.py#L404-L515)

## How does that turn into Lego?

The trainer picks a photo and draws the blobs from that camera angle. Say one pixel needs more blue. In our example, making the blue blob a little brighter changes that pixel by only a fifth as much. That tells the trainer how much influence this blob has on the error it sees.

The blue blob shows up in other pixels too. One might need more blue while its neighbor already has too much. Each pixel’s thread works back through its list to find how changing a blob would affect its error. The GPU adds those contributions together for each blob. The trainer uses that information to change the blob’s color, move it, or reshape it. It can also split a blob where the scene needs finer detail. Then it picks another photo and draws the scene again. That repeated adjustment is what you see in the Lego clip. [Training loop](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/train.py#L920-L979) · [Backward pass](https://github.com/guoriyue/3dgs-warp-scratch/blob/752b4da13b5e4aa9d7139d0d2df2ca9e9503f7eb/backward.py#L608-L706)

I based the renderer on the original 3D Gaussian Splatting implementation. The rules for adding and removing blobs come from Gaussian Splatting Lightning. [Original paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Reference renderer](https://github.com/graphdeco-inria/gaussian-splatting) · [Gaussian Splatting Lightning](https://github.com/yzslab/gaussian-splatting-lightning)
