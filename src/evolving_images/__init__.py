from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

SIZE = (128, 128)
STEPS = 50000
TRIANGLES = 50

source = Path("target.jpg")
destination = Path("results/target_small.jpg")

def score_images(a, b):
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = np.mean(diff ** 2)
    return mse

def load_target():
    with Image.open(source) as image:
        small = ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
        small.save(destination)
    return small

def draw_triangles(triangles):
    canvas =Image.new("RGB", SIZE, "black")
    draw = ImageDraw.Draw(canvas, "RGBA")
    
    for triangle in triangles:
        c1 = (int(triangle[0] * SIZE[0]), int(triangle[1] * SIZE[1]))
        c2 = (int(triangle[2] * SIZE[0]), int(triangle[3] * SIZE[1]))
        c3 = (int(triangle[4] * SIZE[0]), int(triangle[5] * SIZE[1]))

        colour = (int(triangle[6] * 255), int(triangle[7] * 255), int(triangle[8] * 255))
        opacity = int(triangle[9] * 255)
        
        draw.polygon([c1, c2, c3], fill=colour + (opacity,))
    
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
    
    
def main() -> None:
    small = load_target()
    small_array = np.asarray(small)
    
    # Uncomment the following lines to run the random baseline
    # best_picture, best_score = random_baseline(small_array, STEPS)
    # best_picture.save("results/best_random_triangles.png")
    # print(f"Best Random Score: {best_score}")

    parent = np.random.rand(TRIANGLES, 10)
    parent_array = np.asarray(draw_triangles(parent))
    parent_score = score_images(small_array, parent_array)
        
    print(f"Triangles Score: {parent_score}")
    
    frames = []

    for i in range(STEPS):
        if i % 500 == 0:
            print(f"Iteration: {i}, Score: {parent_score}")
            frames.append(draw_triangles(parent))
            
        child = np.copy(parent)
        mutate_index = np.random.randint(0, TRIANGLES)
        mutate_column = np.random.randint(0, 10)
        mutate_value = np.random.uniform(-0.1, 0.1)
        child[mutate_index, mutate_column] += mutate_value
        child[mutate_index, mutate_column] = np.clip(child[mutate_index, mutate_column], 0, 1)
        child_array = np.asarray(draw_triangles(child))
        child_score = score_images(small_array, child_array)
    
        if child_score <= parent_score:
            parent = child
            parent_score = child_score
    
    print(f"Iteration: {i}, Score: {parent_score}")
    picture = draw_triangles(parent)
    picture.save(f"results/mutated_triangles_final.png")
    frames.append(picture)
    save_gif(frames, "results/mutated_triangles.gif")