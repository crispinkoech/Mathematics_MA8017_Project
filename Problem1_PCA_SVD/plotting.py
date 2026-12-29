'''
Plotting functions for reconstructive measure (frobenius error),
explained variance and compression ratio for different k.
'''

import numpy as np
import matplotlib.pyplot as plt

from evaluations import compression_ratio, explained_variance, frobenius_error


def plot_frobenius_error_values(A, U, E, Vt):
    x = range(len(E))
    y = [] # Frobenius errors for different k
    for k in x:
        U_k, E_k, Vt_k = U[:, :k], E[:k], Vt[:k]
        A_k = (U_k @ np.diag(E_k)) @ Vt_k
        error_k = frobenius_error(A, A_k)
        y.append(error_k)
    plt.plot(x, y)
    plt.xlabel("K")
    plt.ylabel("Reconstruction error measure")
    plt.title("K vs Reconstruction error measure")
    plt.show()


def plot_explained_variance(E):
    x = range(len(E))
    y = [] # Explained variance ratio for different k
    for k in x:
        variance = explained_variance(E, E[:k])
        y.append(variance)
    plt.plot(x, y)
    plt.xlabel("K")
    plt.ylabel("Explained variance ratio")
    plt.title("K vs Explained Variance ratio")
    plt.show()


def plot_compression_ratio(A, E):
    M, N = A.shape
    x = range(len(E))
    y = [] # Explained variance ratio for different k
    for k in x:
        ratio = compression_ratio(M, N, k)
        y.append(ratio)
    plt.plot(x, y)
    plt.yscale('log')
    plt.xlabel("K")
    plt.ylabel("Compression ratio")
    plt.title("K vs Compression ratio")
    plt.show()


def plot_reconstructed_images(original, A_k):
    comparison = list(zip(original, A_k))
    _, ax = plt.subplots(len(comparison), 2, figsize=(15, 5 * len(comparison)))
    for i, (ax1, ax2) in enumerate(ax):
        i1, i2 = comparison[i]
        i2 = i2.reshape(i1.shape)
        ax1.axis('off')
        ax2.axis('off')
        ax1.imshow(i1, cmap='grey', vmin=0, vmax=255)
        ax1.set_title(f"{i+1}. Original")
        ax2.imshow(i2, cmap='grey', vmin=0, vmax=255)
        ax2.set_title(f"{i+1}. Compressed")
    plt.show()
