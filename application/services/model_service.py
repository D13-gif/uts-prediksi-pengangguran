"""
Model service for loading and managing ML models.
"""
import joblib
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any


class ModelService:
    """Service for loading and managing ML models."""
    
    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.scaler: Optional[Any] = None
        self.history: Dict[str, Any] = {}
        self._load_models()
    
    def _load_models(self):
        """Load all trained models from disk."""
        models_dir = Path("models")
        
        model_files = {
            'linear_regression': 'linear_regression.pkl',
            'ann': 'ann_model.pkl',
            'rnn': 'rnn_lstm_model.pkl',
            'kmeans': 'kmeans.pkl',
            'backpropagation': 'backprop_model.pkl'
        }
        
        for name, filename in model_files.items():
            model_path = models_dir / filename
            if model_path.exists():
                try:
                    self.models[name] = joblib.load(model_path)
                except Exception:
                    pass
        
        scaler_path = models_dir / "scaler.pkl"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        
        history_files = {
            'ann': 'ann_history.pkl',
            'rnn': 'rnn_history.pkl',
            'backpropagation': 'backprop_history.pkl'
        }
        
        for name, filename in history_files.items():
            history_path = models_dir / filename
            if history_path.exists():
                try:
                    self.history[name] = joblib.load(history_path)
                except Exception:
                    pass
    
    def is_ready(self) -> bool:
        """Check if models are loaded and ready."""
        return len(self.models) > 0
    
    def predict(self, X: np.ndarray) -> Dict[str, Optional[float]]:
        """Make predictions using all available models."""
        predictions = {}
        
        for name, model in self.models.items():
            try:
                if name == 'kmeans':
                    pred = model.predict(X)[0]
                elif hasattr(model, 'predict'):
                    pred = model.predict(X)[0] if len(X.shape) > 1 else model.predict(X.reshape(1, -1))[0]
                else:
                    pred = None
                predictions[name] = float(pred) if pred is not None else None
            except Exception:
                predictions[name] = None
        
        return predictions
    
    def get_model_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict]:
        """Get metrics for all models."""
        metrics = {}
        
        if self.scaler is not None:
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_test_scaled = X_test
        
        from application.utils.evaluation import ModelEvaluator
        
        for name, model in self.models.items():
            if name == 'kmeans':
                continue
            try:
                y_pred = model.predict(X_test_scaled)
                metrics[name] = ModelEvaluator.evaluate_regression(y_test, y_pred)
            except Exception:
                pass
        
        return metrics
    
    def get_loss_history(self) -> Dict[str, Dict]:
        """Get training loss history for neural networks."""
        return {k: v for k, v in self.history.items()}
    
    def get_kmeans_info(self) -> Dict:
        """Get K-means cluster information."""
        kmeans_info_path = Path("models/kmeans_info.pkl")
        if kmeans_info_path.exists():
            return joblib.load(kmeans_info_path)
        return {}