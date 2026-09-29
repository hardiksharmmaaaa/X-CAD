"""Small synthetic grayscale silhouette for software checks, not evaluation data."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parents[1] / 'verification'
out.mkdir(exist_ok=True)
image = Image.new('RGBA', (280, 120), (255, 255, 255, 0))
draw = ImageDraw.Draw(image)
draw.polygon([(25, 65), (160, 34), (175, 55), (70, 79)], fill=(70, 70, 70, 255))
draw.rounded_rectangle((156, 38, 258, 69), radius=8, fill=(125, 125, 125, 255))
draw.ellipse((227, 48, 239, 60), fill=(210, 210, 210, 255))
image.save(out / 'threat-fixture.png')
print(out / 'threat-fixture.png')
