import numpy as np

def svd(A: np.ndarray, error_tolerance=1e-10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Given that the right singular vectors V are the eigenvectors of A_t * A,
    we can use eigen-decomposition to retrieve these eigen vectors and eigen
    values. we can obtain the sigma values E by getting the square root of
    these eigen values.
    '''
    A = np.array(A, dtype=float)

    # 1. Get AtA = A_t * A
    AtA = A.T @ A

    # 2. Get eigenvectors and values using eigen decomposition,
    # and sort lambdas/V in descending order
    lambdas, V = np.linalg.eigh(AtA)
    lambdas, V = lambdas[::-1], V[:, ::-1]

    # 3. Drop eigenvalues that are effectively zero (rounding noise)
    # relative to the largest one to avoid division by near-zero singular
    # values when computing U
    keep = lambdas > error_tolerance * lambdas[0]
    sigmas = np.sqrt(lambdas[keep])
    V = V[:, keep]

    # 4. Compute U, using the found Vt and E i.e. U = (S * V) * E-1
    U = (A @ V) / sigmas

    return U, sigmas, V.T
    