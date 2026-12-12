
import time
import numpy as np

from objective import (
    objective_function,
    apply_Q,
    compute_b
)


def conjugate_gradient(
        y,
        lam,
        problem,
        blur_sigma=2.0,
        max_iter=1000,
        tol=1e-6
):

    # Initial solution
    x = y.copy()

    history = {
        "objective": [],
        "gradient_norm": [],
        "step_size": []
    }

    start_time = time.perf_counter()

    # Compute b
    b = compute_b(y, problem, blur_sigma)

    # Initial residual
    r = b - apply_Q(
        x, lam, problem, blur_sigma
    )

    # Initial search direction
    p = r.copy()

    for k in range(max_iter + 1):

        # Calculate the actual gradient norm
        grad_norm = np.linalg.norm(
            apply_Q(x, lam, problem, blur_sigma) - b
        )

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

        # Hessian-vector product
        Qp = apply_Q(
            p, lam, problem, blur_sigma
        )

        rr = np.sum(r * r)
        denominator = np.sum(p * Qp)

        if denominator <= 0:
            raise ValueError(
                "Non-positive curvature detected"
            )

        # Step size
        alpha = rr / denominator

        history["step_size"].append(alpha)

        # Update solution
        x = x + alpha * p

        # Update residual
        r_new = r - alpha * Qp

        # Calculate beta
        beta = np.sum(r_new * r_new) / rr

        # Update search direction
        p = r_new + beta * p

        r = r_new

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

    # Run Conjugate Gradient
    result = conjugate_gradient(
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

    print("\nConjugate Gradient solution:")
    print(result["image"])

    print("\nAnalytical solution:")
    print(exact_solution)

    print("\nIterations:", result["iterations"])
    print("Runtime:", result["runtime"])
    print("Converged:", result["converged"])
    print("Solution error:", error)
    print("Test passed:", error < 1e-6)