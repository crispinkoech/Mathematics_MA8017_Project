"""
Simple verification using svd implementation, built in svd package and
manual implementation of SVD


Expected interface in svd.py:
    U, S, Vt = svd(A)

"""

import numpy as np
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "Problem1_PCA_SVD"))
from svd import svd as svd


def main():
    A = np.array([[3.0, 0.0],
                  [4.0, 5.0]])

    # Custom implementation
    U_custom, S_custom, Vt_custom = svd(A)
    A_custom = U_custom@np.diag(S_custom)@Vt_custom

    
    # NumPy implementation
    U_numpy, S_numpy, Vt_numpy = np.linalg.svd(A, full_matrices=False)

    A_numpy = U_numpy @ np.diag(S_numpy) @ Vt_numpy

    print("Original matrix A:")
    print(A)

    print("\n--- Custom SVD implementation ---")
    print("U:\n", U_custom)
    print("\nSigma:\n", S_custom)
    print("\nVt:\n", Vt_custom)
    print("\nReconstructed A:\n", A_custom)


    print("\n--- NumPy SVD implementation ---")
    print("U:\n", U_numpy)
    print("\nSigma:\n", S_numpy)
    print("\nVt:\n", Vt_numpy)
    print("\nReconstructed A:\n", A_numpy)


if __name__ == "__main__":
    main()
