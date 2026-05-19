"""
Model evaluation utilities for unemployment prediction.
"""
import numpy as np


class ModelEvaluator:
    """Evaluation metrics for regression and clustering models."""
    
    @staticmethod
    def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """Calculate regression metrics: MAE, RMSE, R², MAPE."""
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        
        # MAE
        mae = float(np.mean(np.abs(y_true - y_pred)))
        
        # RMSE
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        
        # R²
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
        
        # MAPE (handle division by zero)
        mask = y_true != 0
        if np.any(mask):
            mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        else:
            mape = 0.0
        
        return {
            'mae': round(mae, 6),
            'rmse': round(rmse, 6),
            'r2': round(r2, 6),
            'mape': round(mape, 4)
        }
    
    @staticmethod
    def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict:
        """Calculate clustering metrics."""
        from sklearn.metrics import silhouette_score, calinski_harabasz_score
        
        metrics = {
            'n_clusters': len(np.unique(labels)),
            'n_samples': len(labels)
        }
        
        if len(np.unique(labels)) > 1 and len(labels) > 2:
            metrics['silhouette'] = float(silhouette_score(X, labels))
            metrics['calinski_harabasz'] = float(calinski_harabasz_score(X, labels))
        
        return metrics
    
    @staticmethod
    def print_metrics(model_name: str, metrics: dict):
        """Print metrics in a formatted way."""
        print(f"\n  {model_name}:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"    {key.upper():15s}: {value:.6f}")
            else:
                print(f"    {key.upper():15s}: {value}")