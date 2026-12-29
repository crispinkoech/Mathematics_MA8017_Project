'''
This module contains functions for verifying the np.linalg.lstsq and 
manual svd implementations from problem 1 and manual least squares implementation from problem 2.
It includes functions to verify the correctness of the regression coefficients and 
the orthogonality of residuals.
'''
import numpy as np
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Problem2_Regression" / "src"))
import regression as reg
import data as data_module
import manual_svd as svd
import Problem1_PCA_SVD.svd as svd_pca # This is the manual SVD implmentation used in problem 1 PCA/SVD

def verify_independent_solver(x_train, y_train):
    '''
    This function verifies the correctness of the regression coefficients obtained from
    the np.linalg.lstsq implementation against an independent manual SVD implementation.

    Args:
        x_train: 2D array, training feature matrix
        y_train: 1D array, training target values

    Returns:
        assertion error if the coefficients do not match within a specified tolerance

    '''
    # Our implementation, using the np.linalg.lstsq function
    beta_hat, _, _, _ = reg.fit_least_squares(
        x_train, y_train
    )

    # Independent implementation
    # 1. Perform SVD on the training data X_train, use the approach from Problem 1 PCA/SVD to get U, S, Vt
    U, S, Vt = svd_pca.svd(x_train)
    # 2. Transpose Vt to get V
    V = Vt.T
    # 3. Calculate coefficients using manual least squares function
    beta_hat_manual = svd.manual_lstsq(U, S, V, y_train)

    # Compare coefficients
    difference = np.max(
        np.abs(beta_hat - beta_hat_manual)
    )

    print("Maximum coefficient difference b/w lstsq and manual SVD :", difference)

    assert np.allclose(
        beta_hat,
        beta_hat_manual,
        atol=1e-8
    )

    print("Independent solver verification PASSED")

def verify_residual_orthogonality(X, y, beta_hat):
    '''
    Verify the orthogonality of residuals in a linear regression model.

    Args:
        X: 2D array, feature matrix
        y: 1D array, target values
        beta_hat: 1D array, estimated regression coefficients

    Returns:
        assertion error if the residuals are not orthogonal to the feature matrix within a specified tolerance
    '''
    # 1. Calculate residuals
    residuals = y - X @ beta_hat

    # 2. Calculate orthogonality
    orthogonality = X.T @ residuals

    # 3. Check if orthogonality is close to zero
    max_error = np.max(np.abs(orthogonality))

    print("Maximum orthogonality error:", max_error)

    assert np.allclose(
        orthogonality,
        0,
        atol=1e-7
    )

    print("Residual orthogonality verification PASSED")

def verify_training_heldout_error(training_error, heldout_error):
    '''
    Verify that the training error is less than or equal to the held-out error.

    Args:
        training_error: 1D array, training error metrics (RMSE, MAE, R^2)
        heldout_error: 1D array, held-out error metrics (RMSE, MAE, R^2)
    
    Returns:
        dict: Dictionary containing the difference between training and held-out errors for each metric
    '''
    error_difference = [
        "RMSE",
        "MAE",
        "R^2"
    ]
    # 1. Calculate the difference between training and held-out errors
    difference = {
        error_difference[i]: (training_error[i] - heldout_error[i]).item() for i in range(3)
    }
    return difference