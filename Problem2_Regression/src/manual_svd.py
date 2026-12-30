'''
Manual SVD Implementation for Linear Regression Verification
This module provides functions to compute the Singular Value Decomposition (SVD) of a matrix and use it for linear regression verification. It includes functions to calculate the right and left singular vectors, verify orthonormality, reconstruct the original matrix, and perform least squares regression using the SVD components.
Functions:
    _jacobi_eigen(A, tolerance=1e-10, max_iterations=10000): Calculate eigenvalues and eigenvectors of a real symmetric matrix using the Jacobi method.
    _calculate_singular_values(eigenvalues): Calculate singular values from eigenvalues.
    calculate_right_singular_vectors(X): Calculate right singular vectors and singular values of matrix X.
    calculate_left_singular_vectors(X, singular_values, V): Calculate left singular vectors of matrix X given singular values and right singular vectors.
    verify_orthonormality(U, V): Verify the orthonormality of matrices U and V.
    reconstruct_matrix(U, S, V): Reconstruct the original matrix from its SVD components.
    manual_lstsq(U, S, V, y): Perform least squares regression using SVD components to compute regression coefficients.
'''
import numpy as np

def _jacobi_eigen(A, tolerance=1e-10, max_iterations=10000):
    """
    Calculate eigenvalues and eigenvectors of a
    real symmetric matrix using the Jacobi method.

    Args:
        A: 2D array, real symmetric matrix

    Returns:
        eigenvalues: 1D array, sorted descending
        eigenvectors: matrix with eigenvectors in columns
    """

    # Step 1: Copy the input matrix
    A = np.array(A, dtype=float, copy=True)

    n = A.shape[0]

    # Check that the matrix is square and symmetric
    if A.shape[1] != n:
        raise ValueError("Matrix must be square")

    if not np.allclose(A, A.T, atol=tolerance):
        raise ValueError("Matrix must be symmetric")

    # Step 2: Initialize eigenvector matrix
    V = np.eye(n)

    # Step 3: Iteratively eliminate off-diagonal elements
    for iteration in range(max_iterations):

        # Find largest off-diagonal element
        p, q = 0, 1
        max_value = 0.0

        for i in range(n):
            for j in range(i + 1, n):

                if abs(A[i, j]) > max_value:
                    max_value = abs(A[i, j])
                    p, q = i, j

        # Check convergence
        if max_value < tolerance:
            break

        # Step 4: Calculate rotation parameters
        tau = (A[q, q] - A[p, p]) / (2 * A[p, q])

        if tau >= 0:
            t = 1.0 / (tau + np.sqrt(1 + tau**2))
        else:
            t = -1.0 / (-tau + np.sqrt(1 + tau**2))

        c = 1.0 / np.sqrt(1 + t**2)
        s = t * c

        # Step 5: Construct Jacobi rotation matrix
        J = np.eye(n)

        J[p, p] = c
        J[q, q] = c
        J[p, q] = s
        J[q, p] = -s

        # Step 6: Rotate the matrix
        A = J.T @ A @ J

        # Maintain numerical symmetry
        A = (A + A.T) / 2

        # Step 7: Accumulate eigenvectors
        V = V @ J

    else:
        raise RuntimeError("Jacobi method did not converge")

    # Step 8: Extract eigenvalues
    eigenvalues = np.diag(A).copy()

    # Step 9: Sort eigenvalues in descending order
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    V = V[:, order]

    return eigenvalues, V


def _calculate_singular_values(eigenvalues):
    '''
    Calculate singular values from eigenvalues.

    Args:
        eigenvalues: 1D array of eigenvalues

    Returns:
        singular_values: 1D array of singular values
    '''

    # Remove tiny negative values caused by numerical errors
    eigenvalues = np.maximum(eigenvalues, 0.0)

    # Calculate singular values
    singular_values = np.sqrt(eigenvalues)

    return singular_values


def calculate_right_singular_vectors(X):
    '''
    Calculate right singular vectors and singular values of matrix X.

    Args:
        X: 2D array, input matrix
    
    Returns:
        singular_values: 1D array of singular values
        V: 2D array, right singular vectors (columns)
    '''

    # Step 1: Calculate X transpose X
    B = X.T @ X

    # Step 2: Calculate eigenvalues and eigenvectors
    eigenvalues, V = _jacobi_eigen(B)

    # Step 3: Calculate singular values
    singular_values = _calculate_singular_values(
        eigenvalues
    )

    return singular_values, V


def calculate_left_singular_vectors(X, singular_values, V):
    '''
    Calculate left singular vectors of matrix X given singular values and right singular vectors.

    Args:
        X: 2D array, input matrix
        singular_values: 1D array of singular values
        V: 2D array, right singular vectors (columns)

    Returns:
        U: 2D array, left singular vectors (columns)
        S: 1D array, singular values
        V: 2D array, right singular vectors (columns)
    '''

    # Step 1: Determine numerical rank
    tolerance = (
        np.finfo(float).eps
        * max(X.shape)
        * singular_values[0]
    )

    # Step 2: Keep only nonzero singular values
    rank = np.sum(singular_values > tolerance)

    S = singular_values[:rank]
    V = V[:, :rank]

    # Step 3: Calculate U
    U = (X @ V) / S[np.newaxis, :]

    return U, S, V


def verify_orthonormality(U, V):
    '''
    Verify the orthonormality of matrices U and V.

    Args:
        U: 2D array, left singular vectors (columns)
        V: 2D array, right singular vectors (columns)
    
    Returns:
        None
    '''

    print("U orthonormality:")
    print(np.allclose(
        U.T @ U,
        np.eye(U.shape[1]),
        atol=1e-8
    ))

    print("\nV orthonormality:")
    print(np.allclose(
        V.T @ V,
        np.eye(V.shape[1]),
        atol=1e-8
    ))


def reconstruct_matrix(U, S, V):
    '''
    Reconstruct the original matrix from its SVD components.

    Args:
        U: 2D array, left singular vectors (columns)
        S: 1D array, singular values
        V: 2D array, right singular vectors (columns)

    Returns:
        X_reconstructed: 2D array, reconstructed matrix
    '''

    # Construct diagonal Sigma matrix
    Sigma = np.diag(S)

    # Reconstruct original matrix
    X_reconstructed = U @ Sigma @ V.T

    return X_reconstructed

def manual_lstsq(U, S, V, y):
    '''
    Perform least squares regression using SVD components and observed values to compute regression coefficients.
    This function try to solve: beta_hat = V * S^-1 * U^T * y, where:
    - U^T: Transpose of left singular vectors (rows)
    - S^-1: Pseudoinverse of singular values (1D array)
    - V: Right singular vectors (columns)
    - y: Observed values

    Args:
        U: 2D array, left singular vectors (columns)
        S: 1D array, singular values
        V: 2D array, right singular vectors (columns)
        y: 1D array, observed values

    Returns:
        beta: 1D array, regression coefficients
    '''
    # Ensure y is a one-dimensional array
    y = np.asarray(y).reshape(-1)

    # Step 1: Project y onto the left singular vectors
    projected = U.T @ y

    # Step 2: Divide by singular values, which is equivalent to multiplying by the pseudoinverse of S
    scaled = projected / S

    # Step 3: Calculate regression coefficients
    beta = V @ scaled

    return beta
