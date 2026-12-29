'''
Minimal verification for our internal svd implementation (guided with some help
from AI). We verify its results for orthonomality (for U_np and V_t), verify
sigmas against numpy's svd and verify the reconstruction of S.
'''

import numpy as np

from Problem1_PCA_SVD.svd import svd
from Problem1_PCA_SVD.evaluations import explained_variance

def verify_svd_U_and_V(S):
    U, E, Vt = svd(S)
    rank = len(E)
    assert np.allclose(U.T @ U, np.eye(rank))
    assert np.allclose(Vt @ Vt.T, np.eye(rank))


def verify_svd_against_np(S):
    _, E, _ = svd(S)
    _, E_np, _ = np.linalg.svd(S, full_matrices=False)
    rank = len(E)
    assert np.allclose(E, E_np[:rank])
    assert np.allclose(E_np[rank:], 0.0, atol=1e-9)


def verify_svd_reconstruction(S):
    U, E, Vt = svd(S)
    assert np.allclose(
        (U @ np.diag(E)) @ Vt,
        S,
    )


def verify_svd_mean(S):
    mean = np.mean(S, axis=1, keepdims=True)
    _, E1, _ = svd(S)
    _, E2, _ = svd(S - mean)
    assert explained_variance(E1, E1[:1]) > explained_variance(E2, E2[:1])


S = [[2, 2],
     [1, -1],
     [2, 2],
     [-1, 1]]

verify_svd_U_and_V(S)
verify_svd_against_np(S)
verify_svd_reconstruction(S)

S2 = [[10, 11,  9],
     [10,  9, 11],
     [10, 11, 10],
     [10, 10,  9]]

verify_svd_mean(S2)