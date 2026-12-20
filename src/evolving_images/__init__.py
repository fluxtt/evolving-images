from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

SIZE = (128, 128)

def score_images(a, b):
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = np.mean(diff ** 2)
    return mse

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
    
    canvas.save("triangles.png")
    return canvas
    
def main() -> None:
    source = Path("target.jpg")
    destination = Path("target_small.jpg")

    with Image.open(source) as image:
        small = ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
        small.save(destination)

    triangles = np.random.rand(50, 10)
    
    canvas_array = np.asarray(draw_triangles(triangles))
    small_array = np.asarray(small)
    
    # print(f"Small Image Score: {score_images(small_array, small_array)}") # This should be 0 as it is the same image
    
    print(f"Triangles Score: {score_images(small_array, canvas_array)}")