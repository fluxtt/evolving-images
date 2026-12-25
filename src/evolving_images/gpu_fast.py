import time

import numpy as np
import warp as wp
from PIL import Image

SIZE = 128
DEVICE = "cuda"


@wp.func
def draw_pixel(triangles: wp.array3d(dtype=wp.float32), picture: int, x: int, y: int):
    colour = wp.vec3(0.0, 0.0, 0.0)

    for t in range(triangles.shape[1]):
        ax = int(triangles[picture, t, 0] * 128.0)
        ay = int(triangles[picture, t, 1] * 128.0)
        bx = int(triangles[picture, t, 2] * 128.0)
        by = int(triangles[picture, t, 3] * 128.0)
        cx = int(triangles[picture, t, 4] * 128.0)
        cy = int(triangles[picture, t, 5] * 128.0)

        s1 = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        s2 = (cx - bx) * (y - by) - (cy - by) * (x - bx)
        s3 = (ax - cx) * (y - cy) - (ay - cy) * (x - cx)

        if (s1 >= 0 and s2 >= 0 and s3 >= 0) or (s1 <= 0 and s2 <= 0 and s3 <= 0):
            new = wp.vec3(triangles[picture, t, 6], triangles[picture, t, 7], triangles[picture, t, 8]) * 255.0
            opacity = triangles[picture, t, 9]
            colour = colour * (1.0 - opacity) + new * opacity

    return colour


@wp.kernel
def score_pixels(
    triangles: wp.array3d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.vec3),
    errors: wp.array2d(dtype=wp.float32),
):
    picture, y, x = wp.tid()
    diff = draw_pixel(triangles, picture, x, y) - target[y, x]
    # One total for each row of the picture
    wp.atomic_add(errors, picture, y, wp.dot(diff, diff))


@wp.kernel
def draw_pixels(triangles: wp.array3d(dtype=wp.float32), canvas: wp.array3d(dtype=wp.vec3)):
    picture, y, x = wp.tid()
    canvas[picture, y, x] = draw_pixel(triangles, picture, x, y)


def score_batch(population, target):
    """Draw and score all pictures. Gives back one MSE for each picture."""
    count = len(population)
    triangles = wp.array(population, dtype=wp.float32, device=DEVICE)
    errors = wp.zeros((count, SIZE), dtype=wp.float32, device=DEVICE)
    wp.launch(score_pixels, dim=(count, SIZE, SIZE), inputs=[triangles, target, errors], device=DEVICE)
    return errors.numpy().sum(axis=1) / (SIZE * SIZE * 3)


def draw_one(triangles):
    """Draw one picture and give it back as a Pillow image."""
    batch = wp.array(triangles[None], dtype=wp.float32, device=DEVICE)
    canvas = wp.zeros((1, SIZE, SIZE), dtype=wp.vec3, device=DEVICE)
    wp.launch(draw_pixels, dim=(1, SIZE, SIZE), inputs=[batch, canvas], device=DEVICE)
    return Image.fromarray(canvas.numpy()[0].astype(np.uint8))


def load_target(path):
    picture = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return wp.array(picture, dtype=wp.vec3, device=DEVICE)


if __name__ == "__main__":
    target = load_target("results/target_small.jpg")
    rng = np.random.default_rng(0)

    score_batch(rng.random((10, 50, 10)), target)  # warm-up, not timed
    draw_one(rng.random((50, 10))).save("results/gpu_fast_picture.png")

    for size in [1, 10, 100, 1000, 5000]:
        population = rng.random((size, 50, 10))
        repeats = 10
        start = time.perf_counter()
        for i in range(repeats):
            score_batch(population, target)
        seconds = time.perf_counter() - start
        print(f"Batch of {size}: {size * repeats / seconds:.0f} pictures per second")