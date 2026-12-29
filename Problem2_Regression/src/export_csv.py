"""
Export results to a CSV file.
"""
import pandas as pd
from pathlib import Path
import data as data_module

def export_evaluation_csv(results, filename):
    filename = Path(filename)
    error_analysis_columns = data_module.ERROR_ANALYSIS
    evaluation_df = pd.DataFrame({
            "Error Analysis": error_analysis_columns, 
            "Results": results
        })
    # Create directory if it doesn't exist
    filename.parent.mkdir(parents=True, exist_ok=True)
    # Export to CSV
    evaluation_df.to_csv(filename, index=False)
    # Verify export
    assert filename.exists(), "Evaluation CSV was not created."
    assert filename.stat().st_size > 0, "Evaluation CSV is empty."

def export_coefficients_csv(beta_hat, filename):
    # Feature names, including intercept
    filename = Path(filename)
    coefficient_names = ["INTERCEPT"] + data_module.FEATURE_COLUMNS
    # Create coefficient table
    coefficient_table = pd.DataFrame({
        "Feature": coefficient_names,
        "Coefficient": beta_hat
    })
    # Create directory if it doesn't exist
    filename.parent.mkdir(parents=True, exist_ok=True)
    # Export to CSV
    coefficient_table.to_csv(
        filename,
        index=False
    )
    # Verify export
    assert filename.exists(), "Evaluation CSV was not created."
    assert filename.stat().st_size > 0, "Evaluation CSV is empty."

def export_predictions_csv(y_train, y_train_pred, y_test, y_test_pred,
                           train_residuals, test_residuals, 
                           filename):
    filename = Path(filename)
    # Training predictions
    train_results = pd.DataFrame({
        "Dataset": "Training",
        "Actual_Price": y_train,
        "Predicted_Price": y_train_pred,
        "Residual": train_residuals
    })

    # Test predictions
    test_results = pd.DataFrame({
        "Dataset": "Test",
        "Actual_Price": y_test,
        "Predicted_Price": y_test_pred,
        "Residual": test_residuals
    })

    # Combine both datasets
    prediction_results = pd.concat(
        [train_results, test_results],
        ignore_index=True
    )

    # Create directory if it doesn't exist
    filename.parent.mkdir(parents=True, exist_ok=True)
    # Export to CSV
    prediction_results.to_csv(
        filename,
        index=False
    )
    # Verify export
    assert filename.exists(), "Evaluation CSV was not created."
    assert filename.stat().st_size > 0, "Evaluation CSV is empty."