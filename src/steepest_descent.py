import time
import numpy as np

from objective import (
    objective_function,
    gradient,
    apply_Q
)


def steepest_descent(
        y,
        lam,
        problem,
        blur_sigma=2.0,
        max_iter=1000,
        tol=1e-6
):

    # Initial solution
    x = y.copy()

    # Store convergence information
    history = {
        "objective": [],
        "gradient_norm": [],
        "step_size": []
    }

    start_time = time.perf_counter()

    for k in range(max_iter + 1):

        # Calculate gradient
        g = gradient(
            x, y, lam, problem, blur_sigma
        )

        grad_norm = np.linalg.norm(g)

        # Calculate objective value
        f = objective_function(
            x, y, lam, problem, blur_sigma
        )

        history["objective"].append(f)
        history["gradient_norm"].append(grad_norm)

        # Stopping condition
        if grad_norm <= tol:
            break

        if k == max_iter:
            break

        # Exact line search
        Qg = apply_Q(
            g, lam, problem, blur_sigma
        )

        numerator = np.sum(g * g)
        denominator = np.sum(g * Qg)

        if denominator <= 0:
            raise ValueError(
                "Non-positive curvature detected"
            )

        alpha = numerator / denominator

        history["step_size"].append(alpha)

        # Update solution
        x = x - alpha * g

    elapsed_time = time.perf_counter() - start_time

    return {
        "image": x,
        "history": history,
        "iterations": k,
        "runtime": elapsed_time,
        "converged": grad_norm <= tol
    }

if __name__ == "__main__":

    y = np.array([
        [0.2, 0.8],
        [0.4, 0.6]
    ])

    lam = 0.1

    # Run Steepest Descent
    result = steepest_descent(
        y=y,
        lam=lam,
        problem="denoising"
    )

    # Finite difference matrix
    D = np.array([
        [-1, 1, 0, 0],
        [0, 0, -1, 1],
        [-1, 0, 1, 0],
        [0, -1, 0, 1]
    ])

    # Analytical solution
    M = np.eye(4) + lam * (D.T @ D)

    exact_solution = np.linalg.solve(
        M, y.flatten()
    ).reshape(2, 2)

    # Compare the solutions
    error = np.linalg.norm(
        result["image"] - exact_solution
    )

    print("Input image:")
    print(y)

    print("\nSteepest Descent solution:")
    print(result["image"])

    print("\nAnalytical solution:")
    print(exact_solution)

    print("\nIterations:", result["iterations"])
    print("Runtime:", result["runtime"])
    print("Converged:", result["converged"])
    print("Solution error:", error)
    print("Test passed:", error < 1e-6)