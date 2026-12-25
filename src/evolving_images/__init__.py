import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from skimage.metrics import structural_similarity
from concurrent.futures import ProcessPoolExecutor

SIZE = (128, 128)
STEPS = 50000
TRIANGLES = 50

source = Path("target.jpg")
destination = Path("results/target_small.jpg")

def score_images(a, b):
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = np.mean(diff ** 2)
    return mse

def score_images_ssim(a, b):
    ssim = structural_similarity(a, b, channel_axis=2, data_range=255)
    return 1 - ssim

def score_images_mixed(a, b):
    mse = score_images(a, b)
    ssim = score_images_ssim(a, b)
    return ssim + mse / 4000  # Adjust the weight of MSE as needed

def load_target():
    with Image.open(source) as image:
        small = ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
        small.save(destination)
    return small

SCALE = np.array([128, 128, 128, 128, 128, 128, 255, 255, 255, 255])

def draw_triangles(triangles):
    canvas =Image.new("RGB", SIZE, "black")
    draw = ImageDraw.Draw(canvas, "RGBA")
    
    for numbers in (triangles * SCALE).astype(int).tolist():
        draw.polygon(numbers[:6], fill=tuple(numbers[6:]))
    
    return canvas

def save_gif(frames, path):
    big_frames = [frame.resize((512, 512), Image.Resampling.NEAREST) for frame in frames]
    # 100 ms for each picture, 2 seconds for the last one
    durations = [100] * (len(big_frames) - 1) + [2000]
    big_frames[0].save(
        path,
        save_all=True,
        append_images=big_frames[1:],
        duration=durations,
        loop=0,
    )
    
def random_baseline(small_array, steps):
    best_score = float("inf")
    best_picture = None
    
    for i in range(steps):
        random_triangles = np.random.rand(TRIANGLES, 10)
        random_picture = draw_triangles(random_triangles)
        random_array = np.asarray(random_picture)
        random_score = score_images(small_array, random_array)
        
        if random_score < best_score:
            best_score = random_score
            best_picture = random_picture
            
    return best_picture, best_score
    
def simple_evolution(small_array, steps, seed, score_function=score_images):
    np.random.seed(seed)
    parent = np.random.rand(TRIANGLES, 10)
    parent_array = np.asarray(draw_triangles(parent))
    parent_score = score_function(small_array, parent_array)
    history = []

    for i in range(steps):
        if i % 30 == 0:
            history.append(parent_score)    
        child = np.copy(parent)
        mutate_index = np.random.randint(0, TRIANGLES)
        mutate_column = np.random.randint(0, 10)
        mutate_value = np.random.uniform(-0.1, 0.1)
        child[mutate_index, mutate_column] += mutate_value
        child[mutate_index, mutate_column] = np.clip(child[mutate_index, mutate_column], 0, 1)
        child_array = np.asarray(draw_triangles(child))
        child_score = score_function(small_array, child_array)

        if child_score <= parent_score:
            parent = child
            parent_score = child_score

    return draw_triangles(parent), parent_score, history
    

def tournament_selection(population, scores):
    picks = np.random.randint(0, len(population), size=3)
    winner = picks[0]
    for p in picks:
        if scores[p] < scores[winner]:
            winner = p
    return population[winner]
    
def genetic_algorithm(small_array, steps, mutation_rate, seed):
    np.random.seed(seed)
    population = np.random.rand(30, TRIANGLES, 10)  # 30 individuals in the population
    
    best_score = float("inf")
    best_picture = None
    history = []
    
    for i in range(steps):
        scores = []
        
        for individual in population:
            individual_array = np.asarray(draw_triangles(individual))
            score = score_images(small_array, individual_array)
            scores.append(score)
        
        best_index = np.argmin(scores)
        if scores[best_index] < best_score:
            best_score = scores[best_index]
            best_picture = draw_triangles(population[best_index])
        
        history.append(best_score)

        # Selection: Keep the top 10 individuals
        top_indices = np.argsort(scores)[:10]
        top_individuals = population[top_indices]
        
        # Crossover: Create new individuals by averaging pairs of top individuals
        new_population = []
        for j in range(29):
            parent1 = tournament_selection(population, scores)
            parent2 = tournament_selection(population, scores)
            child = parent1.copy()
            for t in range(TRIANGLES):
                if np.random.rand() < 0.5:
                    child[t] = parent2[t]
            new_population.append(child)
        
        # Mutation: Randomly mutate some individuals
        for individual in new_population:
            if np.random.rand() < mutation_rate:
                mutate_index = np.random.randint(0, TRIANGLES)
                mutate_column = np.random.randint(0, 10)
                mutate_value = np.random.uniform(-0.1, 0.1)
                individual[mutate_index, mutate_column] += mutate_value
                individual[mutate_index, mutate_column] = np.clip(individual[mutate_index, mutate_column], 0, 1)
        
        new_population.append(top_individuals[0])  # Keep the best individual
        population = np.array(new_population)
    
    return best_picture, best_score, history

def save_graph(simple_histories, genetic_histories, path):
    simple_line = np.median(simple_histories, axis=0)
    genetic_line = np.median(genetic_histories, axis=0)
    pictures = np.arange(len(simple_line)) * 30

    fig, ax = plt.subplots()
    ax.plot(pictures, simple_line, label="Simple evolution")
    ax.plot(pictures, genetic_line, label="Genetic algorithm")
    ax.set_xlabel("Scored pictures")
    ax.set_ylabel("Median score (MSE, lower is better)")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)    

def stage_3(small_array, generations):
    simple_scores = []
    genetic_scores = []
    simple_histories = []
    genetic_histories = []
    
    pictures = generations * 30  # both versions score this many pictures
    
    for seed in range(5):
        simple_picture, simple_score, simple_history = simple_evolution(small_array, pictures, seed)
        genetic_picture, genetic_score, genetic_history = genetic_algorithm(small_array, generations, 1.0, seed)
        simple_scores.append(simple_score)
        genetic_scores.append(genetic_score)
        simple_histories.append(simple_history)
        genetic_histories.append(genetic_history)
        print(f"Seed {seed}: simple {simple_score:.0f}, genetic {genetic_score:.0f}")

    print(f"Median: simple {np.median(simple_scores):.0f}, genetic {np.median(genetic_scores):.0f}")

    # These are the pictures from the last seed
    simple_picture.save("results/simple_evolution.png")
    genetic_picture.save("results/genetic_algorithm.png")

    # Save the evolution graphs
    save_graph(simple_histories, genetic_histories, "results/evolution_graph.png")

def save_comparison(pictures, labels, path):
    fig, axes = plt.subplots(1, len(pictures), figsize=(4 * len(pictures), 4.6))
    for ax, picture, label in zip(axes, pictures, labels):
        ax.imshow(picture, interpolation="nearest")
        ax.set_xlabel(label, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

def stage_4() -> None:
    small = load_target()
    small_array = np.asarray(small)
    
    mse_picture, mse_score, _ = simple_evolution(small_array, STEPS, None, score_images)
    mse_picture.save("results/stage4_mse.png")
    print(f"MSE score: {mse_score:.0f}")
    
    ssim_picture, ssim_score, _ = simple_evolution(small_array, STEPS, None, score_images_ssim)
    ssim_picture.save("results/stage4_ssim.png")
    print(f"SSIM score: {ssim_score:.3f}")
    
    mixed_picture, mixed_score, _ = simple_evolution(small_array, STEPS, None, score_images_mixed)
    mixed_picture.save("results/stage4_mixed_2.png")
    print(f"Mixed score: {mixed_score:.3f}")
    
    save_comparison(
        [small, mse_picture, ssim_picture, mixed_picture],
        ["Target", f"MSE ({mse_score:.0f})", f"SSIM ({ssim_score:.3f})", f"Mixed ({mixed_score:.3f})"],
        "results/stage4_comparison.png",
    )
    Image.open("results/stage4_comparison.png").show()
    
    
def main() -> None:
    small = load_target()
    small_array = np.asarray(small)
    steps = 20000
    workers = 16
       
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(simple_evolution, small_array, steps, seed, score_images) for seed in range(workers)]
        results = [job.result() for job in jobs]
    seconds = time.perf_counter() - start

    total_pictures = steps * workers
    print(f"{workers} workers: {seconds:.2f} seconds, {total_pictures / seconds:.0f} pictures per second")
    for seed, (picture, score, history) in enumerate(results):
        print(f"Seed {seed}: {score:.0f}")