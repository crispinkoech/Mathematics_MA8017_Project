'''Feature columns for the regression model.'''
FEATURE_COLUMNS = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "LSTAT"
]

'''Target column for the regression model.'''
TARGET_COLUMN = "target"

'''Error analysis metrics for model evaluation.'''
ERROR_ANALYSIS = [
        'RMSE_Train',
        'MAE_Train',
        'R2_Train',
        'RMSE_Test',
        'MAE_Test',
        'R2_Test'
    ]
