import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd

def comprehensive_evaluation(y_true, y_pred):
    """
    Full evaluation metrics with MAPE.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    metrics_df = pd.DataFrame({
        'MAE': [mae],
        'RMSE': [rmse],
        'R2': [r2],
        'MAPE %': [mape]
    })
    
    return metrics_df


def compare_models(results_dict):
    """
    Compare multiple models.
    """
    comparison = pd.DataFrame(results_dict).T
    return comparison.round(4)

