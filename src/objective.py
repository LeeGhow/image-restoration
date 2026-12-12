import numpy as np
from scipy.ndimage import gaussian_filter

def apply_A(x, problem, blur_sigma=2.0):

    if problem == "denoising":
        return x.copy()

    elif problem == "deblurring":
        return gaussian_filter(
            x,
            sigma=blur_sigma,
            mode="reflect"
        )

    else:
        raise ValueError("Unknown problem type")

def apply_AT(x, problem, blur_sigma=2.0):

        return apply_A(x, problem, blur_sigma)

def apply_D(x):

    horizontal = x[:, 1:] - x[:, :-1]

    vertical = x[1:, :] - x[:-1, :]

    return horizontal, vertical

def apply_DTD(x):

    horizontal, vertical = apply_D(x)

    result = np.zeros_like(x)

    # Horizontal contribution
    result[:, :-1] -= horizontal
    result[:, 1:] += horizontal

    # Vertical contribution
    result[:-1, :] -= vertical
    result[1:, :] += vertical

    return result

def objective_function(x, y, lam, problem, blur_sigma=2.0):

    # Data fidelity term
    residual = apply_A(x, problem, blur_sigma) - y
    data_fidelity = np.sum(residual**2)

    # Regularization term
    horizontal, vertical = apply_D(x)

    regularization = (
        np.sum(horizontal**2)
        + np.sum(vertical**2)
    )

    # Total objective function
    return data_fidelity + lam * regularization

def gradient(x, y, lam, problem, blur_sigma=2.0):

    residual = apply_A(x, problem, blur_sigma) - y

    data_gradient = 2 * apply_AT(
        residual,
        problem,
        blur_sigma
    )

    regularization_gradient = 2 * lam * apply_DTD(x)

    return data_gradient + regularization_gradient

def apply_Q(x, lam, problem, blur_sigma=2.0):

    Ax = apply_A(x, problem, blur_sigma)

    ATAx = apply_AT(Ax, problem, blur_sigma)

    return 2 * ATAx + 2 * lam * apply_DTD(x)

def compute_b(y, problem, blur_sigma=2.0):

    return 2 * apply_AT(y, problem, blur_sigma)


def check_gradient(problem):

    rng = np.random.default_rng(42)

    x = rng.random((8, 8))
    y = rng.random((8, 8))

    lam = 0.1
    epsilon = 1e-5

    # Generate a random unit direction
    v = rng.normal(size=x.shape)
    v = v / np.linalg.norm(v)

    # Numerical directional derivative
    f_plus = objective_function(
        x + epsilon * v, y, lam, problem
    )

    f_minus = objective_function(
        x - epsilon * v, y, lam, problem
    )

    numerical = (f_plus - f_minus) / (2 * epsilon)

    # Analytical directional derivative
    grad = gradient(x, y, lam, problem)
    analytical = np.sum(grad * v)

    # Relative error
    error = abs(numerical - analytical) / max(
        1.0, abs(numerical), abs(analytical)
    )

    print(f"\nProblem: {problem}")
    print(f"Numerical derivative: {numerical:.10f}")
    print(f"Analytical derivative: {analytical:.10f}")
    print(f"Relative error: {error:.2e}")
    print(f"Gradient test passed: {error < 1e-6}")


def check_hessian(problem):

    rng = np.random.default_rng(42)

    x = rng.random((8, 8))
    y = rng.random((8, 8))

    u = rng.normal(size=x.shape)
    v = rng.normal(size=x.shape)

    lam = 0.1

    # Hessian-vector products
    Qu = apply_Q(u, lam, problem)
    Qv = apply_Q(v, lam, problem)

    # Test 1: Symmetry
    left = np.sum(u * Qv)
    right = np.sum(v * Qu)

    symmetry_test = np.isclose(left, right)

    # Test 2: Positive definiteness check
    quadratic_value = np.sum(v * Qv)

    pd_test = quadratic_value > 0

    # Test 3: Gradient consistency
    grad = gradient(x, y, lam, problem)

    Qx = apply_Q(x, lam, problem)
    b = compute_b(y, problem)

    consistency_test = np.allclose(grad, Qx - b)

    print(f"\nProblem: {problem}")
    print("Symmetry test:", symmetry_test)
    print("Quadratic value:", quadratic_value)
    print("Positive definiteness check:", pd_test)
    print("Gradient consistency:", consistency_test)



if __name__ == "__main__":
        check_gradient("deblurring")

        check_hessian("denoising")
        check_hessian("deblurring")