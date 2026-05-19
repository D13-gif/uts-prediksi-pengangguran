"""
Data preprocessing utilities for unemployment prediction.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import joblib


class DataPreprocessor:
    """Handles data loading and preprocessing for unemployment prediction."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.scaler = None
        self.feature_names = None
        
    def load_data(self) -> pd.DataFrame:
        """Load the unemployment dataset."""
        csv_path = self.data_dir / "unemployment_dataset.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            return df
        else:
            raise FileNotFoundError(f"Dataset not found at {csv_path}")
    
    def preprocess(self, df: pd.DataFrame, fit_scaler: bool = True):
        """Preprocess the dataframe and return train/test splits."""
        feature_cols = ['tpt_februari', 'tpt_agustus', 'tpak_februari', 
                        'tpak_agustus', 'tahun', 'ipm', 'lama_sekolah']
        
        X = df[feature_cols].values
        y = df['unemployment_rate'].values
        
        if fit_scaler:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call preprocess with fit_scaler=True first.")
            X_scaled = self.scaler.transform(X)
        
        self.feature_names = feature_cols
        return X_scaled, X_scaled, y, y  # Return full data for both train/test
    
    def get_feature_names(self) -> list:
        """Return feature names."""
        return self.feature_names or []
    
    def save_processed_data(self, X_train, X_test, y_train, y_test):
        """Save processed data to numpy files."""
        data_dir = Path("data")
        np.save(data_dir / "X_train.npy", X_train)
        np.save(data_dir / "X_test.npy", X_test)
        np.save(data_dir / "y_train.npy", y_train)
        np.save(data_dir / "y_test.npy", y_test)
        
        scaler_path = Path("models") / "scaler.pkl"
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, scaler_path)