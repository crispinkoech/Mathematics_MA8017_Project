'''
Contains functions used to evaluate different k values chosen
for reconstruction.
'''

import numpy as np

def frobenius_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    x_c_k = np.sqrt(((original - reconstructed) ** 2).sum())
    x_c = np.sqrt((original ** 2).sum())
    error_rate = x_c_k / x_c
    return error_rate


def explained_variance(E: np.ndarray, E_k: np.ndarray) -> float:
    original = (E ** 2).sum()
    retained = (E_k ** 2).sum()
    return retained / original


def compression_ratio(M: int, N: int, k: int) -> float:
    '''
    For a M by N dataset, original scalars are M * N
    If we keep k components from E, then we use:
    - U[:, :k] -> scalars kept are M * k
    - E[:k] -> scalars kept are k
    - Vt[:k] -> scalars kept are k * N
    - Mean values -> scalars needed are M
    Thus, retained scalars are k * (M + N + 1) + M
    '''
    original = M * N
    retained = k * (M + N + 1) + M
    return original / retained