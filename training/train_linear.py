"""
Linear Regression Model Training
Algorithm 1 of 5 for Unemployment Rate Prediction
"""
import sys
from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.utils.preprocessing import DataPreprocessor
from app.utils.evaluation import ModelEvaluator


def train_linear_regression():
    """Train and save Linear Regression model."""
    
    print("\n" + "="*60)
    print("ALGORITHM 1: LINEAR REGRESSION")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor(data_dir="data")
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    preprocessor.save_processed_data(X_train, X_test, y_train, y_test)
    
    # Train model
    print("\n📊 Training Linear Regression...")
    model = LinearRegression(fit_intercept=True)
    model.fit(X_train, y_train)
    print("✓ Model trained")
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics_train = ModelEvaluator.evaluate_regression(y_train, y_pred_train)
    metrics_test = ModelEvaluator.evaluate_regression(y_test, y_pred_test)
    
    print("\n📈 TRAINING METRICS:")
    ModelEvaluator.print_metrics("Linear Regression (Train)", metrics_train)
    print("\n📉 TEST METRICS:")
    ModelEvaluator.print_metrics("Linear Regression (Test)", metrics_test)
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "linear_regression.pkl"
    joblib.dump(model, model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    # Save feature importance
    feature_importance = {
        name: float(coef)
        for name, coef in zip(preprocessor.get_feature_names(), model.coef_)
    }
    
    print("\n🎯 Feature Importance (Top 5):")
    sorted_importance = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
    for feature, importance in sorted_importance[:5]:
        print(f"  {feature:20s}: {importance:10.6f}")
    
    return model, metrics_test


if __name__ == "__main__":
    train_linear_regression()
    print("\n✅ Linear Regression training completed!")
