from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

from steepest_descent import steepest_descent


BASE_DIR = Path(__file__).resolve().parent.parent

# Load ground truth image
original = np.load(
    BASE_DIR / "data/processed/kodim02.npy"
)

# Load noisy observation
noisy = np.load(
    BASE_DIR / "data/noisy/kodim02.npy"
)

# Regularization parameter
lam = 0.1

# Run optimization algorithm
result = steepest_descent(
    y=noisy,
    lam=lam,
    problem="denoising",
    max_iter=1000,
    tol=1e-6
)

restored = result["image"]

# Calculate image quality metrics
print("MSE Before:", mean_squared_error(original, noisy))
print("MSE After:", mean_squared_error(original, restored))

print("PSNR Before:", peak_signal_noise_ratio(
    original, noisy, data_range=1.0
))

print("PSNR After:", peak_signal_noise_ratio(
    original, restored, data_range=1.0
))

print("SSIM Before:", structural_similarity(
    original, noisy, data_range=1.0
))

print("SSIM After:", structural_similarity(
    original, restored, data_range=1.0
))

print("Iterations:", result["iterations"])
print("Runtime:", result["runtime"])
print("Converged:", result["converged"])

# Display images
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

images = [original, noisy, restored]

titles = [
    "Original Image",
    "Noisy Image",
    "Steepest Descent"
]

for ax, image, title in zip(axes, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()