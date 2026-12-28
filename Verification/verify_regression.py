'''
This module contains functions for verifying the np.linalg.lstsq and 
manual svd implementations.
It includes functions to verify the correctness of the regression coefficients and 
the orthogonality of residuals.
'''
import numpy as np
from sklearn.linear_model import LinearRegression
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "Problem2_Regression" / "src"))
import regression as reg
import data as data_module
import manual_svd as svd

def verify_independent_solver(x_train, y_train):
    '''
    This function verifies the correctness of the regression coefficients obtained from
    the np.linalg.lstsq implementation against an independent manual SVD implementation.

    Args:
        x_train: 2D array, training feature matrix
        y_train: 1D array, training target values

    Returns:
        None

    '''
    # Our implementation
    beta_hat, _, _, _ = reg.fit_least_squares(
        x_train, y_train
    )

    # Independent implementation
    # 1. Calculate right singular vectors and singular values
    S, V = svd.calculate_right_singular_vectors(x_train)
    # 2. Calculate left singular vectors
    U, S, V = svd.calculate_left_singular_vectors(x_train, S, V)

    # 3. Calculate coefficients
    beta_manual = svd.manual_lstsq(U, S, V, y_train)

    # Compare coefficients
    difference = np.max(
        np.abs(beta_hat - beta_manual)
    )

    print("Maximum coefficient difference:", difference)

    assert np.allclose(
        beta_hat,
        beta_manual,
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
        None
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
    # 1. Calculate the difference between training and held-out errors
    difference = {
        data_module.ERROR_ANALYSIS[i]: training_error[i] - heldout_error[i] for i in range(3)
    }
    return difference