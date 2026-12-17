from pathlib import Path
from PIL import Image, ImageOps

SIZE = (128, 128)

def main() -> None:
    source = Path("target.jpg")
    destination = Path("target_small.jpg")

    with Image.open(source) as image:
        small = ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
        small.save(destination)
