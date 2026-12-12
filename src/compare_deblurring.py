from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

from steepest_descent import steepest_descent
from conjugate_gradient import conjugate_gradient


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load images
original = np.load(
    BASE_DIR / "data/processed/kodim02.npy"
)

blurred = np.load(
    BASE_DIR / "data/blurred/kodim02.npy"
)

# Common optimization parameters
lam = 0.001
blur_sigma = 2.0
max_iter = 1000
tol = 1e-6

# Run Steepest Descent
sd_result = steepest_descent(
    y=blurred,
    lam=lam,
    problem="deblurring",
    blur_sigma=blur_sigma,
    max_iter=max_iter,
    tol=tol
)

# Run Conjugate Gradient
cg_result = conjugate_gradient(
    y=blurred,
    lam=lam,
    problem="deblurring",
    blur_sigma=blur_sigma,
    max_iter=max_iter,
    tol=tol
)

# Restored images
sd_image = sd_result["image"]
cg_image = cg_result["image"]


# Calculate performance metrics
def calculate_metrics(name, image, result=None):

    return {
        "Method": name,
        "MSE": mean_squared_error(original, image),
        "PSNR": peak_signal_noise_ratio(
            original, image, data_range=1.0
        ),
        "SSIM": structural_similarity(
            original, image, data_range=1.0
        ),
        "Iterations": result["iterations"] if result else None,
        "Runtime": result["runtime"] if result else None,
        "Converged": result["converged"] if result else None
    }


# Comparison table
metrics = [
    calculate_metrics("Blurred Image", blurred),
    calculate_metrics("Steepest Descent", sd_image, sd_result),
    calculate_metrics("Conjugate Gradient", cg_image, cg_result)
]

df = pd.DataFrame(metrics)

print(df.to_string(index=False))

# Compare numerical solutions
solution_difference = np.linalg.norm(
    sd_image - cg_image
)

print("\nSolution difference:", solution_difference)

# Save results
df.to_csv(
    RESULTS_DIR / "denoising_comparison.csv",
    index=False
)

# Display all images
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

images = [
    original,
    blurred,
    sd_image,
    cg_image
]

titles = [
    "Original Image",
    "Blurred Image",
    "Steepest Descent",
    "Conjugate Gradient"
]

for ax, image, title in zip(axes, images, titles):

    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "denoising_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Convergence analysis

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Objective function convergence
axes[0].plot(
    sd_result["history"]["objective"],
    label="Steepest Descent",
    marker="o"
)

axes[0].plot(
    cg_result["history"]["objective"],
    label="Conjugate Gradient",
    marker="s"
)

axes[0].set_title("Objective Function Convergence")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Objective Value")
axes[0].legend()
axes[0].grid(True)

# Gradient norm convergence
axes[1].semilogy(
    sd_result["history"]["gradient_norm"],
    label="Steepest Descent",
    marker="o"
)

axes[1].semilogy(
    cg_result["history"]["gradient_norm"],
    label="Conjugate Gradient",
    marker="s"
)

axes[1].axhline(
    y=tol,
    color="red",
    linestyle="--",
    label="Tolerance"
)

axes[1].set_title("Gradient Norm Convergence")
axes[1].set_xlabel("Iteration")
axes[1].set_ylabel("Gradient Norm")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "denoising_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()