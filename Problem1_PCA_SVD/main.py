import os
import matplotlib.pyplot as plt
import numpy as np

from svd import svd
from evaluations import (
    compression_ratio,
    explained_variance,
    frobenius_error,
)
from plotting import (
    plot_compression_ratio,
    plot_explained_variance,
    plot_frobenius_error_values,
    plot_reconstructed_images,
)

# Change path to where you have the images
FOLDERS_PATH = '../Data/Problem1_dataset/att_faces'

images = []

for f in os.listdir(FOLDERS_PATH):
    if not f.startswith('s'): continue
    images.extend(
        plt.imread(f'{FOLDERS_PATH}/{f}/{image_name}')
        for image_name in os.listdir(f"{FOLDERS_PATH}/{f}")
    )

# - Reshape 2D image to 1D array
# - Set rows to features (i.e. specific grayscale value at x,y in each image)
#   and columns to samples (i.e. the bytes for a specific image)
original = np.array([i.reshape(-1) for i in images]).T

# Center the dataset (using mean on the features)
A = original.astype(float)
mean = A.mean(axis=1, keepdims=True)
print(mean.shape, A.shape)
A -= mean

# Compute svd on centered image
U, E, Vt = svd(A)

# Plot for entire range of k
plot_frobenius_error_values(A, U, E, Vt)
plot_explained_variance(E)
plot_compression_ratio(A, E)

# Test reconstruction with different values of k
for k in (75, 150, 225, 300, 375):
    U_k, E_k, Vt_k = U[:, :k], E[:k], Vt[:k]
    A_k = (U_k @ np.diag(E_k)) @ Vt_k

    print(f"For k = {k}:")
    M, N = A.shape
    print(f"- Compression ratio: {compression_ratio(M, N, k)}")
    print(f"- Explained variance: {explained_variance(E, E_k)}")
    print(f"- Reconstruction measure: {frobenius_error(A, A_k)}")

    # Add back the mean to recover brightness value
    A_k += mean

    # Visually compare some images from the dataset
    plot_reconstructed_images(images[:3], A_k.T[:3])
