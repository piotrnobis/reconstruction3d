import os
from pathlib import Path
from PIL import Image
import numpy as np

def convert_grayscale_masks(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for img_file in input_dir.glob('*'):
        if img_file.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']:
            continue
        img = Image.open(img_file).convert('L')
        arr = np.array(img, dtype=np.uint8)
        arr[arr == 1] = 85
        arr[arr == 2] = 170
        out_path = output_dir / img_file.name
        Image.fromarray(arr).save(out_path)
        print(f"Saved: {out_path}")

if __name__ == '__main__':
    convert_grayscale_masks('masks_raw', 'masks_edit')
