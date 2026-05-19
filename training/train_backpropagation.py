"""
Backpropagation Neural Network Training
Algorithm 5 of 5 for Unemployment Rate Prediction
"""
import sys
from pathlib import Path
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.utils.preprocessing import DataPreprocessor
from app.utils.evaluation import ModelEvaluator


def train_backpropagation():
    """Train and save Backpropagation neural network model."""
    
    print("\n" + "="*60)
    print("ALGORITHM 5: BACKPROPAGATION NEURAL NETWORK")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor(data_dir="data")
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    preprocessor.save_processed_data(X_train, X_test, y_train, y_test)
    
    input_dim = X_train.shape[1]
    print(f"\n📊 Input dimension: {input_dim}")
    
    # Build model with backpropagation
    print("\n🏗️  Building Backpropagation architecture...")
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),  # 3 hidden layers
        activation='relu',
        solver='adam',  # Adam optimizer with backpropagation
        learning_rate_init=0.001,
        max_iter=500,
        batch_size=16,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        verbose=False
    )
    
    print("""✓ Model architecture:
  Input Layer: {} features
  Hidden Layer 1: 64 neurons + ReLU
  Hidden Layer 2: 32 neurons + ReLU
  Hidden Layer 3: 16 neurons + ReLU
  Output Layer: 1 neuron (linear)
  
  Optimizer: Adam (with backpropagation)
  Learning rate: 0.001
  Batch size: 16
  Max iterations: 500""".format(input_dim))
    
    # Train model
    print("\n📚 Training Backpropagation Network...")
    model.fit(X_train, y_train)
    print(f"✓ Training completed ({model.n_iter_} iterations)")
    print(f"✓ Training loss: {model.loss_:.6f}")
    
    # Evaluate
    print("\n📈 TRAINING METRICS:")
    y_pred_train = model.predict(X_train)
    metrics_train = ModelEvaluator.evaluate_regression(y_train, y_pred_train)
    ModelEvaluator.print_metrics("Backpropagation (Train)", metrics_train)
    
    print("\n📉 TEST METRICS:")
    y_pred_test = model.predict(X_test)
    metrics_test = ModelEvaluator.evaluate_regression(y_test, y_pred_test)
    ModelEvaluator.print_metrics("Backpropagation (Test)", metrics_test)
    
    # Training convergence info
    print("\n🔄 Training Convergence:")
    print(f"  Iterations to convergence: {model.n_iter_}")
    print(f"  Training loss: {model.loss_:.6f}")
    print(f"  Final learning rate: {model.learning_rate_init:.6f}")
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "backprop_model.pkl"
    joblib.dump(model, model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    # Save training history (loss curve)
    loss_history = {
        'loss_curve': model.loss_curve_ if hasattr(model, 'loss_curve_') else [],
        'n_iterations': model.n_iter_
    }
    joblib.dump(loss_history, models_dir / "backprop_history.pkl")
    print(f"💾 Training history saved")
    
    return model, metrics_test


if __name__ == "__main__":
    train_backpropagation()
    print("\n✅ Backpropagation training completed!")
