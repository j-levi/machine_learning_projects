# your_loader.py
import os
import numpy as np
from PIL import Image

def load_spectrograms(root_dir, img_size=(128,128)):
    """
    Walk each class subfolder under `root_dir`, load every .png,
    resize to img_size, convert to grayscale array [0,1], and stack.
    Returns an array of shape (N, H, W, 1).
    """
    specs = []
    for cls in sorted(os.listdir(root_dir)):
        cls_path = os.path.join(root_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for fname in os.listdir(cls_path):
            if not fname.lower().endswith(".png"):
                continue
            img = Image.open(os.path.join(cls_path, fname)).convert("L")
            img = img.resize(img_size)
            arr = np.array(img, dtype=np.float32) / 255.0
            specs.append(arr[..., np.newaxis])
    return np.stack(specs, axis=0)
