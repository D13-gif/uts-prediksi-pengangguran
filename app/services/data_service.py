"""
Data service for loading and analyzing data.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any


class DataService:
    """Service for data loading and EDA operations."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self._load_data()
    
    def _load_data(self):
        """Load all data files."""
        csv_path = self.data_dir / "unemployment_dataset.csv"
        if csv_path.exists():
            self.df = pd.read_csv(csv_path)
            # Drop non-numeric columns for analysis
            self.df_numeric = self.df.select_dtypes(include=[np.number])
        
        x_train_path = self.data_dir / "X_train.npy"
        x_test_path = self.data_dir / "X_test.npy"
        y_train_path = self.data_dir / "y_train.npy"
        y_test_path = self.data_dir / "y_test.npy"
        
        if x_train_path.exists():
            self.X_train = np.load(x_train_path)
        if x_test_path.exists():
            self.X_test = np.load(x_test_path)
        if y_train_path.exists():
            self.y_train = np.load(y_train_path)
        if y_test_path.exists():
            self.y_test = np.load(y_test_path)
    
    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return test data for evaluation."""
        if self.X_test is not None and self.y_test is not None:
            return self.X_test, self.y_test
        raise ValueError("Test data not loaded")
    
    def get_dataset_stats(self) -> Dict[str, Any]:
        """Get basic statistics about the dataset."""
        if self.df is None:
            return {}
        
        return {
            'n_samples': len(self.df),
            'n_features': len(self.df.columns) - 1,
            'feature_names': list(self.df.columns[:-1]),
            'target_name': 'unemployment_rate',
            'target_mean': float(self.df['unemployment_rate'].mean()),
            'target_std': float(self.df['unemployment_rate'].std()),
            'target_min': float(self.df['unemployment_rate'].min()),
            'target_max': float(self.df['unemployment_rate'].max()),
            'missing_values': int(self.df.isnull().sum().sum())
        }
    
    def get_correlation_matrix(self) -> Dict[str, Any]:
        """Get correlation matrix for EDA."""
        if self.df_numeric is None:
            return {}
        
        corr_matrix = self.df_numeric.corr()
        
        return {
            'columns': list(corr_matrix.columns),
            'correlations': corr_matrix.values.tolist()
        }
    
    def get_distribution_data(self) -> Dict[str, Any]:
        """Get distribution data for target variable."""
        if self.df_numeric is None or 'unemployment_rate' not in self.df_numeric.columns:
            return {}
        
        target = self.df_numeric['unemployment_rate']
        return {
            'mean': float(target.mean()),
            'median': float(target.median()),
            'std': float(target.std()),
            'min': float(target.min()),
            'max': float(target.max()),
            'q25': float(target.quantile(0.25)),
            'q75': float(target.quantile(0.75))
        }
    
    def get_missing_values(self) -> Dict[str, int]:
        """Get missing value counts per column."""
        if self.df is None:
            return {}
        
        return {col: int(self.df[col].isnull().sum()) for col in self.df.columns}
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance based on correlation with target."""
        if self.df_numeric is None:
            return {}
        
        if 'unemployment_rate' not in self.df_numeric.columns:
            return {}
        
        target = self.df_numeric['unemployment_rate']
        features = [col for col in self.df_numeric.columns if col != 'unemployment_rate']
        
        importance = {}
        for feat in features:
            corr = abs(self.df_numeric[feat].corr(target))
            importance[feat] = float(corr)
        
        return importance