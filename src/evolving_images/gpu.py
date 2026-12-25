import time
import torch
from PIL import Image

DEVICE = "cuda"

steps = torch.arange(128, device=DEVICE, dtype=torch.int32)
ys = steps.reshape(128, 1)  # one column: y changes from row to row
xs = steps.reshape(1, 128)  # one row: x changes from column to column


def draw_batch(population):
    count = len(population)
    canvas = torch.zeros(count, 128, 128, 3, device=DEVICE)

    corners = (population[:, :, :6] * 128).int()
    colours = population[:, :, 6:9] * 255
    opacities = population[:, :, 9]

    for t in range(population.shape[1]):
        ax, ay, bx, by, cx, cy = corners[:, t].T.reshape(6, count, 1, 1)
        colour = colours[:, t].reshape(count, 1, 1, 3)
        opacity = opacities[:, t].reshape(count, 1, 1, 1)

        # Each side of the triangle: a thin column (y part) and a thin row (x part)
        y1, x1 = (bx - ax) * (ys - ay), (by - ay) * (xs - ax)
        y2, x2 = (cx - bx) * (ys - by), (cy - by) * (xs - bx)
        y3, x3 = (ax - cx) * (ys - cy), (ay - cy) * (xs - cx)

        all_plus = (y1 >= x1) & (y2 >= x2) & (y3 >= x3)
        all_minus = (y1 <= x1) & (y2 <= x2) & (y3 <= x3)
        inside = all_plus | all_minus

        # Mix in the colour: the weight is the opacity inside, and 0 outside
        canvas.lerp_(colour, inside[:, :, :, None] * opacity)

    return canvas


if __name__ == "__main__":
    torch.manual_seed(0)
    population = torch.rand(10, 50, 10, device=DEVICE)
    pictures = draw_batch(population)  # also the warm-up
    picture = pictures[0].to(torch.uint8).cpu().numpy()
    Image.fromarray(picture).save("results/gpu_picture.png")

    for size in [1, 10, 100, 500, 1000]:
        population = torch.rand(size, 50, 10, device=DEVICE)
        repeats = 10
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(repeats):
            draw_batch(population)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f"Batch of {size}: {size * repeats / seconds:.0f} pictures per second")