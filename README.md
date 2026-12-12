# Image Restoration Using Mathematical Optimization

**EE 608 — Applied Modeling and Optimization**  
Stevens Institute of Technology

## Team Members

- Hatice Seyma Yigit
- Weikai Zhao Sun
- Guanghao Li

## 1. Project Overview

This project investigates mathematical optimization techniques for image denoising and deblurring. Two iterative optimization algorithms are implemented and compared:

- Steepest Descent (SD)
- Conjugate Gradient (CG)

The objective is to restore degraded images while evaluating image restoration quality, convergence performance, and computational efficiency.

## 2. Mathematical Model

The image restoration problem is formulated as an unconstrained quadratic optimization problem consisting of two components:

- Data fidelity term
- Quadratic regularization term based on finite differences

The objective function balances consistency with the observed image and the smoothness of the restored image.

The optimization problem is convex and has a unique global minimizer under the selected experimental conditions.

## 3. Dataset

Five images from the Kodak Lossless True Color Image Suite are used:

- kodim02
- kodim04
- kodim05
- kodim13
- kodim23

**Dataset Source:** https://r0k.us/graphics/kodak/

### Image Preprocessing

- Conversion to grayscale
- Center cropping
- Resizing to 128 × 128 pixels
- Pixel intensity normalization
- Gaussian noise generation
- Gaussian blur generation

## 4. Optimization Methods

### Steepest Descent

Steepest Descent updates the solution in the negative gradient direction using an exact line search for the quadratic objective function.

### Conjugate Gradient

Conjugate Gradient constructs conjugate search directions to solve the symmetric positive definite linear system associated with the quadratic optimization problem.

Both algorithms are implemented in Python using matrix-free operations.

## 5. Experimental Design

The project includes five categories of experiments:

| Experiment | Number of Cases |
|---|---:|
| Full Dataset Comparison | 20 |
| Regularization Parameter Analysis | 24 |
| Noise Sensitivity Analysis | 8 |
| Blur Sensitivity Analysis | 8 |
| Stopping Tolerance Analysis | 16 |
| **Total** | **76** |

Each experimental case is repeated three times for runtime measurement, resulting in 228 optimization runs.

### Baseline Experimental Settings

| Parameter | Value |
|---|---|
| Number of images | 5 |
| Image size | 128 × 128 |
| Random seed | 42 |
| Noise standard deviation | 0.05 |
| Gaussian blur sigma | 2.0 |
| Denoising regularization parameter | 0.1 |
| Deblurring regularization parameter | 0.001 |
| Maximum iterations | 1000 |
| Stopping tolerance | 1e-6 |
| Runtime repetitions | 3 |

## 6. Evaluation Metrics

The following metrics are used to evaluate image restoration quality and algorithm performance:

- Mean Squared Error (MSE)
- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- Number of iterations
- Computational runtime
- Objective function value
- Gradient norm
- Convergence status

## 7. Dependencies

The project uses the following Python libraries:

| Library | Purpose |
|---|---|
| NumPy | Numerical computations and matrix-vector operations |
| SciPy | Gaussian filtering and scientific computing |
| Matplotlib | Image visualization and experimental plots |
| scikit-image | Image preprocessing and quality evaluation |
| Pandas | Experimental data analysis and CSV generation |

The dependency versions used in the development environment are recorded in `requirements.txt`.

## 8. Installation

Clone the repository:

    git clone https://github.com/seymayigit/image-restoration.git

Navigate to the project directory:

    cd image-restoration

Create a Python virtual environment:

    python3 -m venv .venv

Activate the virtual environment on macOS or Linux:

    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

The experiments were developed using Python 3.15.2. Compatibility with other Python versions has not been independently tested.

## 9. Running the Project

### Step 1 — Dataset Preparation

Download the five selected Kodak images from the original dataset website.

Create the following directories if they do not already exist:

    mkdir -p data/original data/processed data/noisy data/blurred

Place the original PNG images in `data/original/`.

### Step 2 — Image Preprocessing

    python src/preprocessing.py

This script prepares the grayscale images and generates noisy and blurred versions.

### Step 3 — Denoising Experiment

    python src/compare_denoising.py

### Step 4 — Deblurring Experiment

    python src/compare_deblurring.py

### Step 5 — Complete Experimental Analysis

    python src/run_experiments.py

This script performs the complete experimental analysis and generates CSV tables, image comparisons, convergence plots, and parameter sensitivity graphs.

## 10. Project Structure

    image-restoration/
    ├── data/
    │   ├── original/
    │   ├── processed/
    │   ├── noisy/
    │   └── blurred/
    ├── src/
    │   ├── preprocessing.py
    │   ├── objective.py
    │   ├── steepest_descent.py
    │   ├── conjugate_gradient.py
    │   ├── test_denoising.py
    │   ├── compare_denoising.py
    │   ├── compare_deblurring.py
    │   └── run_experiments.py
    ├── results/
    │   └── experiments/
    │       ├── images/
    │       ├── graphs/
    │       └── tables/
    ├── .gitignore
    ├── requirements.txt
    └── README.md

The data and results directories are local or generated directories and may not be included in the repository.

## 11. Experimental Results

### Image Denoising

| Metric | Steepest Descent | Conjugate Gradient |
|---|---:|---:|
| Average MSE | 0.001489 | 0.001489 |
| Average PSNR | 28.276934 | 28.276934 |
| Average SSIM | 0.753402 | 0.753402 |
| Average Iterations | 11.0 | 8.4 |
| Average Runtime (s) | 0.002345 | 0.002373 |
| Convergence Rate | 100% | 100% |

### Image Deblurring

| Metric | Steepest Descent | Conjugate Gradient |
|---|---:|---:|
| Average MSE | 0.001621 | 0.001620 |
| Average PSNR | 29.431851 | 29.435847 |
| Average SSIM | 0.882720 | 0.882830 |
| Average Iterations | 1000.0 | 127.8 |
| Average Runtime (s) | 1.037912 | 0.119266 |
| Convergence Rate | 0% | 100% |

These results represent the average performance across the five baseline images.

## 12. Key Findings

- Both algorithms achieved approximately 40.83% average MSE reduction in denoising.
- Conjugate Gradient achieved approximately 60.55% average MSE reduction in deblurring.
- Both algorithms successfully converged in all baseline denoising experiments.
- Conjugate Gradient successfully converged in all baseline deblurring experiments.
- Steepest Descent reached the maximum iteration limit without satisfying the stopping tolerance in the baseline deblurring experiments.
- Conjugate Gradient demonstrated approximately 8.7 times faster measured runtime in baseline deblurring experiments.
- Both algorithms produced similar image restoration quality, despite substantial differences in convergence performance.

## 13. Limitations

- The baseline dataset consists of five images.
- Parameter sensitivity experiments are conducted using Kodak Image 02.
- Image degradation is generated synthetically.
- The baseline deblurring experiments assume a known Gaussian blur operator without additional noise.
- Runtime measurements depend on hardware and implementation details.
- Steepest Descent is limited to a maximum of 1000 iterations.

## 14. Future Work

- Evaluation using larger and more diverse datasets
- Restoration of higher-resolution images
- Combined noise and blur degradation
- Adaptive regularization parameter selection
- Total variation regularization
- Preconditioned Conjugate Gradient
- Numerical condition number estimation
- Real-world image restoration applications

## 15. Reproducibility

Experimental parameters, random seeds, evaluation metrics, and stopping criteria are defined in the source code.

Experimental results are generated as CSV tables and PNG figures. Original dataset images can be downloaded from the dataset source.

## 16. References

- Kodak Lossless True Color Image Suite: https://r0k.us/graphics/kodak/
- NumPy: https://numpy.org/
- SciPy: https://scipy.org/
- scikit-image: https://scikit-image.org/
- Matplotlib: https://matplotlib.org/
- Pandas: https://pandas.pydata.org/
- EE 608 — Applied Modeling and Optimization course materials, Stevens Institute of Technology.

## Academic Purpose

This project was developed as part of EE 608 — Applied Modeling and Optimization at Stevens Institute of Technology.