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
    sigmas = np.sqrt(np.maximum(lambdas, 0.0))
    
    # 3. Keep the values above the error tolerance to account for
    # floating-point values that don't compute to an exact 0.0
    keep = sigmas > error_tolerance
    sigmas = sigmas[keep]
    V = V[:, keep]
    
    # 4. Compute U, using the found Vt and E i.e. U = (S * V) * E-1
    U = (A @ V) / sigmas
    
    return U, sigmas, V.T
    