import time

import numpy as np
import warp as wp

from evolving_images import draw_triangles, load_target, score_images
from evolving_images.gpu_fast import DEVICE, draw_one, score_batch

START_TRIANGLES = 50
FINAL_TRIANGLES = 200
CHILDREN = 100
GENERATIONS = 40000
SEED = 0


def make_children(parent, rng, amount):
    """Copy the parent many times and make one random change in each copy."""
    count = len(parent)
    children = np.repeat(parent[None], amount, axis=0)
    child = np.arange(amount)
    kind = rng.random(amount)
    row = rng.integers(0, count, amount)
    column = rng.integers(0, 10, amount)

    # 45%: change one number a little, as before
    pick = child[kind < 0.45]
    children[pick, row[pick], column[pick]] += rng.uniform(-0.1, 0.1, len(pick))

    # 35%: change one number by a very small amount, for fine details
    pick = child[(kind >= 0.45) & (kind < 0.80)]
    children[pick, row[pick], column[pick]] += rng.normal(0, 0.015, len(pick))

    # 10%: move one corner in x and y together
    pick = child[(kind >= 0.80) & (kind < 0.90)]
    corner = 2 * rng.integers(0, 3, len(pick))
    children[pick, row[pick], corner] += rng.normal(0, 0.05, len(pick))
    children[pick, row[pick], corner + 1] += rng.normal(0, 0.05, len(pick))

    # 5%: replace one triangle with a completely new one
    pick = child[(kind >= 0.90) & (kind < 0.95)]
    children[pick, row[pick]] = rng.random((len(pick), 10))

    # 5%: move one triangle to a different place in the drawing order
    for k in child[kind >= 0.95]:
        others = np.delete(children[k], row[k], axis=0)
        children[k] = np.insert(others, rng.integers(0, count), parent[row[k]], axis=0)

    return np.clip(children, 0, 1)


def add_triangles(parent, i, rng, start_triangles, final_triangles, generations):
    """Add invisible triangles during the first 60% of the run."""
    progress = min(1, i / (0.6 * generations))
    wanted = start_triangles + int((final_triangles - start_triangles) * progress)
    new = rng.random((wanted - len(parent), 10))
    new[:, 9] = 0  # opacity 0: the picture does not change
    return np.concatenate([parent, new])


def evolve(
    small_array,
    start_triangles=START_TRIANGLES,
    final_triangles=FINAL_TRIANGLES,
    children=CHILDREN,
    generations=GENERATIONS,
    seed=SEED,
    log=print,
    show=None,
    frame_count=0,
    should_stop=lambda: False,
):
    """Evolve triangles on the GPU. Gives back the triangles, their score and the GIF frames.

    log gets each line of text. show, if given, gets the current picture each time
    the log prints the score. should_stop is asked before each generation, and
    True ends the run early. frame_count is the number of pictures to keep for a GIF.
    """
    target = wp.array(small_array.astype(np.float32), dtype=wp.vec3, device=DEVICE)
    rng = np.random.default_rng(seed)

    parent = rng.random((start_triangles, 10))
    parent_score = score_batch(parent[None], target)[0]

    # The picture changes most at the start, so the first frames are close together
    frame_generations = set((generations * np.linspace(0, 1, frame_count) ** 2).astype(int).tolist())
    frames = []
    log_every = max(1, generations // 20)

    done = 0
    start = time.perf_counter()
    for i in range(generations):
        if should_stop():
            break
        if i in frame_generations:
            frames.append(draw_one(parent))

        parent = add_triangles(parent, i, rng, start_triangles, final_triangles, generations)
        batch = make_children(parent, rng, children)
        scores = score_batch(batch, target)
        best = np.argmin(scores)
        if scores[best] <= parent_score:
            parent = batch[best]
            parent_score = scores[best]

        done = i + 1
        if done % log_every == 0:
            seconds = time.perf_counter() - start
            log(f"{seconds:6.1f} s, generation {done}, {len(parent)} triangles: {parent_score:.0f}")
            if show:
                show(draw_one(parent))

    seconds = time.perf_counter() - start
    log(f"{done * children / seconds:.0f} pictures per second")
    if frame_count:
        frames.append(draw_one(parent))
    return parent, parent_score, frames


def main():
    small_array = np.asarray(load_target())
    parent, parent_score, _ = evolve(small_array)
    cpu_score = score_images(small_array, np.asarray(draw_triangles(parent)))
    print(f"GPU score: {parent_score:.0f}, same triangles drawn by Pillow: {cpu_score:.0f}")

    draw_one(parent).save("results/gpu_evolution.png")
    np.save("results/gpu_evolution.npy", parent)


if __name__ == "__main__":
    main()
