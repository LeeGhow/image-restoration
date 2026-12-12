
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

from steepest_descent import steepest_descent
from conjugate_gradient import conjugate_gradient
from objective import objective_function


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
NOISY_DIR = BASE_DIR / "data" / "noisy"
BLURRED_DIR = BASE_DIR / "data" / "blurred"

RESULTS_DIR = BASE_DIR / "results" / "experiments"
IMAGES_DIR = RESULTS_DIR / "images"
GRAPHS_DIR = RESULTS_DIR / "graphs"
TABLES_DIR = RESULTS_DIR / "tables"

for directory in [
    RESULTS_DIR,
    IMAGES_DIR,
    GRAPHS_DIR,
    TABLES_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


IMAGE_NAMES = [
    "kodim02",
    "kodim04",
    "kodim05",
    "kodim13",
    "kodim23"
]

MAX_ITER = 1000
TOL = 1e-6

RANDOM_SEED = 42

DENOISING_LAMBDA = 0.1
DEBLURRING_LAMBDA = 0.001

NOISE_SIGMA = 0.05
BLUR_SIGMA = 2.0

RUNTIME_REPEATS = 3


ALGORITHMS = {
    "Steepest Descent": steepest_descent,
    "Conjugate Gradient": conjugate_gradient
}


# ==========================================
# 2. IMAGE QUALITY METRICS
# ==========================================

def calculate_metrics(original, restored):

    return {
        "MSE": mean_squared_error(
            original, restored
        ),

        "PSNR": peak_signal_noise_ratio(
            original,
            restored,
            data_range=1.0
        ),

        "SSIM": structural_similarity(
            original,
            restored,
            data_range=1.0
        )
    }


# ==========================================
# 3. RUN ONE ALGORITHM
# ==========================================

def run_algorithm(
        method,
        original,
        observed,
        lam,
        problem,
        blur_sigma=2.0,
        noise_sigma=0.0,
        tol=TOL,
        max_iter=MAX_ITER
):

    algorithm = ALGORITHMS[method]

    runtimes = []

    # Repeat runtime measurements
    for _ in range(RUNTIME_REPEATS):

        result = algorithm(
            y=observed,
            lam=lam,
            problem=problem,
            blur_sigma=blur_sigma,
            max_iter=max_iter,
            tol=tol
        )

        runtimes.append(result["runtime"])

    restored = result["image"]

    before = calculate_metrics(
        original, observed
    )

    after = calculate_metrics(
        original, restored
    )

    metrics = {
        "Problem": problem,
        "Method": method,
        "Lambda": lam,
        "Noise Sigma": noise_sigma,
        "Blur Sigma": (
            blur_sigma if problem == "deblurring"
            else 0.0
        ),
        "Tolerance": tol,
        "Max Iterations": max_iter,

        "MSE Before": before["MSE"],
        "MSE After": after["MSE"],

        "PSNR Before": before["PSNR"],
        "PSNR After": after["PSNR"],

        "SSIM Before": before["SSIM"],
        "SSIM After": after["SSIM"],

        "MSE Reduction (%)": (
            100 * (before["MSE"] - after["MSE"])
            / before["MSE"]
            if before["MSE"] > 0 else 0
        ),

        "PSNR Improvement": (
            after["PSNR"] - before["PSNR"]
        ),

        "SSIM Improvement": (
            after["SSIM"] - before["SSIM"]
        ),

        "Iterations": result["iterations"],

        "Runtime": float(np.median(runtimes)),

        "Converged": result["converged"],

        "Final Objective": objective_function(
            restored,
            observed,
            lam,
            problem,
            blur_sigma
        ),

        "Final Gradient Norm": (
            result["history"]["gradient_norm"][-1]
        )
    }

    return result, metrics


# ==========================================
# 4. SAVE IMAGE COMPARISON
# ==========================================

def save_image_comparison(
        original,
        observed,
        sd_result,
        cg_result,
        image_name,
        problem
):

    fig, axes = plt.subplots(
        1, 4, figsize=(14, 4)
    )

    images = [
        original,
        observed,
        sd_result["image"],
        cg_result["image"]
    ]

    observed_title = (
        "Noisy Image"
        if problem == "denoising"
        else "Blurred Image"
    )

    titles = [
        "Ground Truth",
        observed_title,
        "Steepest Descent",
        "Conjugate Gradient"
    ]

    for ax, image, title in zip(
            axes, images, titles
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{image_name} — {problem.capitalize()}"
    )

    plt.tight_layout()

    plt.savefig(
        IMAGES_DIR /
        f"{image_name}_{problem}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 5. SAVE CONVERGENCE GRAPHS
# ==========================================

def save_convergence(
        sd_result,
        cg_result,
        image_name,
        problem,
        tol=TOL
):

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for name, result in [
        ("Steepest Descent", sd_result),
        ("Conjugate Gradient", cg_result)
    ]:

        axes[0].plot(
            result["history"]["objective"],
            label=name
        )

        gradient_norm = np.asarray(
            result["history"]["gradient_norm"]
        )

        axes[1].semilogy(
            np.maximum(gradient_norm, 1e-16),
            label=name
        )

    axes[0].set_title(
        "Objective Function Convergence"
    )

    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Objective Value")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].axhline(
        y=tol,
        linestyle="--",
        color="red",
        label="Tolerance"
    )

    axes[1].set_title(
        "Gradient Norm Convergence"
    )

    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Gradient Norm")
    axes[1].legend()
    axes[1].grid(True)

    fig.suptitle(
        f"{image_name} — {problem.capitalize()}"
    )

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR /
        f"{image_name}_{problem}_convergence.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 6. EXPERIMENT 1: FULL DATASET
# ==========================================

def full_dataset_experiment():

    print("\nFULL DATASET EXPERIMENT")

    rows = []
    differences = []

    for image_name in IMAGE_NAMES:

        original = np.load(
            PROCESSED_DIR / f"{image_name}.npy"
        )

        for problem in [
            "denoising",
            "deblurring"
        ]:

            if problem == "denoising":

                observed = np.load(
                    NOISY_DIR / f"{image_name}.npy"
                )

                lam = DENOISING_LAMBDA
                noise_sigma = NOISE_SIGMA

            else:

                observed = np.load(
                    BLURRED_DIR / f"{image_name}.npy"
                )

                lam = DEBLURRING_LAMBDA
                noise_sigma = 0.0

            results = {}

            for method in ALGORITHMS:

                result, metrics = run_algorithm(
                    method,
                    original,
                    observed,
                    lam,
                    problem,
                    noise_sigma=noise_sigma
                )

                metrics["Image"] = image_name

                rows.append(metrics)

                results[method] = result

                print(
                    f"{image_name} | "
                    f"{problem} | "
                    f"{method} | "
                    f"Iterations: {result['iterations']} | "
                    f"Converged: {result['converged']}"
                )

            sd_result = results["Steepest Descent"]
            cg_result = results["Conjugate Gradient"]

            difference = np.linalg.norm(
                sd_result["image"]
                - cg_result["image"]
            )

            differences.append({
                "Image": image_name,
                "Problem": problem,
                "Solution Difference": difference,
                "SD Converged": sd_result["converged"],
                "CG Converged": cg_result["converged"]
            })

            save_image_comparison(
                original,
                observed,
                sd_result,
                cg_result,
                image_name,
                problem
            )

            save_convergence(
                sd_result,
                cg_result,
                image_name,
                problem
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        TABLES_DIR / "full_dataset_results.csv",
        index=False
    )

    pd.DataFrame(differences).to_csv(
        TABLES_DIR / "solution_differences.csv",
        index=False
    )

    return df


# ==========================================
# 7. EXPERIMENT 2: LAMBDA ANALYSIS
# ==========================================

def lambda_experiment():

    print("\nREGULARIZATION PARAMETER ANALYSIS")

    original = np.load(
        PROCESSED_DIR / "kodim02.npy"
    )

    rows = []

    settings = {
        "denoising": [
            0.001, 0.01, 0.05,
            0.1, 0.5, 1.0
        ],

        "deblurring": [
            0.0001, 0.0005, 0.001,
            0.005, 0.01, 0.1
        ]
    }

    for problem, lambda_values in settings.items():

        directory = (
            NOISY_DIR
            if problem == "denoising"
            else BLURRED_DIR
        )

        observed = np.load(
            directory / "kodim02.npy"
        )

        for lam in lambda_values:

            for method in ALGORITHMS:

                result, metrics = run_algorithm(
                    method,
                    original,
                    observed,
                    lam,
                    problem,
                    noise_sigma=(
                        NOISE_SIGMA
                        if problem == "denoising"
                        else 0.0
                    )
                )

                metrics["Image"] = "kodim02"

                rows.append(metrics)

                print(
                    f"{problem} | "
                    f"lambda={lam} | "
                    f"{method} | "
                    f"PSNR={metrics['PSNR After']:.4f}"
                )

    df = pd.DataFrame(rows)

    df.to_csv(
        TABLES_DIR / "lambda_analysis.csv",
        index=False
    )

    return df


# ==========================================
# 8. EXPERIMENT 3: NOISE ANALYSIS
# ==========================================

def noise_experiment():

    print("\nNOISE SENSITIVITY ANALYSIS")

    original = np.load(
        PROCESSED_DIR / "kodim02.npy"
    )

    rng = np.random.default_rng(RANDOM_SEED)

    base_noise = rng.normal(
        0, 1, size=original.shape
    )

    noise_levels = [
        0.01, 0.05, 0.10, 0.20
    ]

    rows = []

    for sigma in noise_levels:

        observed = original + sigma * base_noise

        for method in ALGORITHMS:

            result, metrics = run_algorithm(
                method,
                original,
                observed,
                DENOISING_LAMBDA,
                "denoising",
                noise_sigma=sigma
            )

            metrics["Image"] = "kodim02"

            rows.append(metrics)

            print(
                f"Noise sigma={sigma} | "
                f"{method} | "
                f"PSNR={metrics['PSNR After']:.4f}"
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        TABLES_DIR / "noise_analysis.csv",
        index=False
    )

    return df


# ==========================================
# 9. EXPERIMENT 4: BLUR ANALYSIS
# ==========================================

def blur_experiment():

    print("\nBLUR SENSITIVITY ANALYSIS")

    original = np.load(
        PROCESSED_DIR / "kodim02.npy"
    )

    blur_levels = [
        0.5, 1.0, 2.0, 3.0
    ]

    rows = []

    for sigma in blur_levels:

        observed = gaussian_filter(
            original,
            sigma=sigma,
            mode="reflect"
        )

        for method in ALGORITHMS:

            result, metrics = run_algorithm(
                method,
                original,
                observed,
                DEBLURRING_LAMBDA,
                "deblurring",
                blur_sigma=sigma
            )

            metrics["Image"] = "kodim02"

            rows.append(metrics)

            print(
                f"Blur sigma={sigma} | "
                f"{method} | "
                f"Iterations={result['iterations']}"
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        TABLES_DIR / "blur_analysis.csv",
        index=False
    )

    return df


# ==========================================
# 10. EXPERIMENT 5: TOLERANCE ANALYSIS
# ==========================================

def tolerance_experiment():

    print("\nTOLERANCE ANALYSIS")

    original = np.load(
        PROCESSED_DIR / "kodim02.npy"
    )

    tolerance_values = [
        1e-2, 1e-4, 1e-6, 1e-8
    ]

    rows = []

    for problem in ["denoising", "deblurring"]:

        if problem == "denoising":

            observed = np.load(
                NOISY_DIR / "kodim02.npy"
            )

            lam = DENOISING_LAMBDA
            noise_sigma = NOISE_SIGMA

        else:

            observed = np.load(
                BLURRED_DIR / "kodim02.npy"
            )

            lam = DEBLURRING_LAMBDA
            noise_sigma = 0.0

        for tol in tolerance_values:

            for method in ALGORITHMS:

                result, metrics = run_algorithm(
                    method,
                    original,
                    observed,
                    lam,
                    problem,
                    noise_sigma=noise_sigma,
                    tol=tol
                )

                metrics["Image"] = "kodim02"

                rows.append(metrics)

                print(
                    f"{problem} | "
                    f"Tolerance={tol} | "
                    f"{method} | "
                    f"Iterations={result['iterations']}"
                )

    df = pd.DataFrame(rows)

    df.to_csv(
        TABLES_DIR / "tolerance_analysis.csv",
        index=False
    )

    return df


# ==========================================
# 11. PARAMETER ANALYSIS GRAPHS
# ==========================================

def plot_parameter_analysis(
        df,
        parameter,
        filename,
        log_scale=False,
        reverse_axis=False
):

    problems = df["Problem"].unique()

    metrics = [
        "PSNR After",
        "SSIM After",
        "Iterations",
        "Runtime"
    ]

    for problem in problems:

        subset = df[
            df["Problem"] == problem
        ]

        fig, axes = plt.subplots(
            2, 2, figsize=(12, 9)
        )

        for ax, metric in zip(
                axes.flatten(), metrics
        ):

            for method in ALGORITHMS:

                data = subset[
                    subset["Method"] == method
                ].sort_values(parameter)

                ax.plot(
                    data[parameter],
                    data[metric],
                    marker="o",
                    label=method
                )

                # Mark runs that did not converge
                failed = data[
                    data["Converged"] == False
                ]

                if not failed.empty:

                    ax.scatter(
                        failed[parameter],
                        failed[metric],
                        marker="x",
                        color="red",
                        s=80
                    )

            if log_scale:
                ax.set_xscale("log")

            if reverse_axis:
                ax.invert_xaxis()

            ax.set_xlabel(parameter)
            ax.set_ylabel(metric)
            ax.set_title(
                f"{metric} vs. {parameter}"
            )

            ax.grid(True)
            ax.legend()

        fig.suptitle(
            f"{problem.capitalize()} — "
            f"{parameter} Analysis\n"
            "Red X: stopping tolerance not reached"
        )

        plt.tight_layout()

        plt.savefig(
            GRAPHS_DIR /
            f"{problem}_{filename}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)


# ==========================================
# 12. SUMMARY TABLE
# ==========================================

def create_summary(df):

    summary = df.groupby(
        ["Problem", "Method"]
    ).agg(
        Average_MSE=("MSE After", "mean"),
        Average_PSNR=("PSNR After", "mean"),
        Average_SSIM=("SSIM After", "mean"),
        Average_Iterations=("Iterations", "mean"),
        Average_Runtime=("Runtime", "mean"),
        Average_MSE_Reduction=(
            "MSE Reduction (%)", "mean"
        ),
        Average_PSNR_Improvement=(
            "PSNR Improvement", "mean"
        ),
        Convergence_Rate=("Converged", "mean"),
        Total_Runs=("Converged", "size")
    ).reset_index()

    summary["Convergence_Rate"] *= 100

    summary.to_csv(
        TABLES_DIR / "summary_results.csv",
        index=False
    )

    print("\nFINAL SUMMARY")

    print(
        summary.to_string(index=False)
    )

    return summary


# ==========================================
# 13. MAIN PROGRAM
# ==========================================

def main():

    # Verify that input data exists
    for image_name in IMAGE_NAMES:

        for directory in [
            PROCESSED_DIR,
            NOISY_DIR,
            BLURRED_DIR
        ]:

            path = directory / f"{image_name}.npy"

            if not path.exists():

                raise FileNotFoundError(
                    f"Missing input file: {path}"
                )

    full_df = full_dataset_experiment()

    lambda_df = lambda_experiment()

    noise_df = noise_experiment()

    blur_df = blur_experiment()

    tolerance_df = tolerance_experiment()

    plot_parameter_analysis(
        lambda_df,
        "Lambda",
        "lambda_analysis",
        log_scale=True
    )

    plot_parameter_analysis(
        noise_df,
        "Noise Sigma",
        "noise_analysis"
    )

    plot_parameter_analysis(
        blur_df,
        "Blur Sigma",
        "blur_analysis"
    )

    plot_parameter_analysis(
        tolerance_df,
        "Tolerance",
        "tolerance_analysis",
        log_scale=True,
        reverse_axis=True
    )

    create_summary(full_df)

    # Combine all experimental results
    all_results = pd.concat([
        full_df.assign(
            Experiment="Full Dataset"
        ),

        lambda_df.assign(
            Experiment="Lambda Analysis"
        ),

        noise_df.assign(
            Experiment="Noise Analysis"
        ),

        blur_df.assign(
            Experiment="Blur Analysis"
        ),

        tolerance_df.assign(
            Experiment="Tolerance Analysis"
        )

    ], ignore_index=True)

    all_results.to_csv(
        TABLES_DIR / "all_experiments.csv",
        index=False
    )

    print("\n" + "=" * 50)

    print("ALL EXPERIMENTS COMPLETED")

    print("Total experimental cases:", len(all_results))

    print("Results directory:", RESULTS_DIR)

    print("=" * 50)


if __name__ == "__main__":

    main()
