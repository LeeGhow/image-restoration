from pathlib import Path

import numpy as np
from skimage import io, color, transform, util
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
ORIGINAL_DIR = BASE_DIR / "data" / "original"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
NOISY_DIR = BASE_DIR / "data" / "noisy"
BLURRED_DIR = BASE_DIR / "data" / "blurred"

# Image parameters
IMAGE_SIZE = (128, 128)

# Noise and blur parameters
NOISE_SIGMA = 0.05
BLUR_SIGMA = 2.0

# Reproducibility
RANDOM_SEED = 42

print(BASE_DIR)
print(ORIGINAL_DIR.exists())

def preprocess_image(image_path):

    # 1. Read the original image
    image = io.imread(image_path)

    # 2. Normalize pixel values
    image = util.img_as_float(image)

    # 3. Convert RGB to grayscale
    if image.ndim == 3:
        image = color.rgb2gray(image)

    # 4. Center crop
    height, width = image.shape
    side = min(height, width)

    top = (height - side) // 2
    left = (width - side) // 2

    image = image[top:top + side, left:left + side]

    # 5. Resize the image
    image = transform.resize(
        image,
        IMAGE_SIZE,
        anti_aliasing=True
    )

    return image

def process_all_images():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(ORIGINAL_DIR.glob("*.png"))

    for image_path in image_paths:

        # Preprocess the image
        image = preprocess_image(image_path)

        # Save numerical data
        np.save(
            PROCESSED_DIR / f"{image_path.stem}.npy",
            image
        )

        # Save image for visualization
        io.imsave(
            PROCESSED_DIR / image_path.name,
            util.img_as_ubyte(image)
        )

        print(f"Processed: {image_path.name}")
        print(f"Shape: {image.shape}")
        print(f"Pixel range: [{image.min():.4f}, {image.max():.4f}]")
        print("-" * 40)

    print(f"Total processed images: {len(image_paths)}")


def add_gaussian_noise(image, sigma, rng):

    noise = rng.normal(
        loc=0,
        scale=sigma,
        size=image.shape
    )

    noisy_image = image + noise

    return noisy_image


def generate_noisy_images():

    NOISY_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    image_paths = sorted(PROCESSED_DIR.glob("*.npy"))

    for image_path in image_paths:

        # Load clean image
        image = np.load(image_path)

        # Add Gaussian noise
        noisy_image = add_gaussian_noise(
            image,
            NOISE_SIGMA,
            rng
        )

        # Save numerical data
        np.save(
            NOISY_DIR / f"{image_path.stem}.npy",
            noisy_image
        )

        # Save PNG for visualization
        io.imsave(
            NOISY_DIR / f"{image_path.stem}.png",
            util.img_as_ubyte(
                np.clip(noisy_image, 0, 1)
            )
        )

        print(f"Noisy image saved: {image_path.stem}")

    print(f"Total noisy images: {len(image_paths)}")


def add_gaussian_blur(image, sigma):

    blurred_image = gaussian_filter(
        image,
        sigma=sigma,
        mode="reflect"
    )

    return blurred_image

def generate_blurred_images():

    BLURRED_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(PROCESSED_DIR.glob("*.npy"))

    for image_path in image_paths:

        # Load clean image
        image = np.load(image_path)

        # Apply Gaussian blur
        blurred_image = add_gaussian_blur(
            image,
            BLUR_SIGMA
        )

        # Save numerical data
        np.save(
            BLURRED_DIR / f"{image_path.stem}.npy",
            blurred_image
        )

        # Save PNG for visualization
        io.imsave(
            BLURRED_DIR / f"{image_path.stem}.png",
            util.img_as_ubyte(
                np.clip(blurred_image, 0, 1)
            )
        )

        print(f"Blurred image saved: {image_path.stem}")

    print(f"Total blurred images: {len(image_paths)}")

if __name__ == "__main__":

    process_all_images()

    generate_noisy_images()

    generate_blurred_images()