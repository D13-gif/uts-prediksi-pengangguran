"""
Artificial Neural Network (ANN) Training
Algorithm 2 of 5 for Unemployment Rate Prediction
"""
import sys
from pathlib import Path
import numpy as np
import joblib

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.utils.preprocessing import DataPreprocessor
from app.utils.evaluation import ModelEvaluator

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("ERROR: TensorFlow not installed. Install with: pip install tensorflow")


def train_ann():
    """Train and save Artificial Neural Network model."""
    
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow/Keras required for ANN training")
    
    print("\n" + "="*60)
    print("ALGORITHM 2: ARTIFICIAL NEURAL NETWORK (ANN)")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor(data_dir="data")
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    preprocessor.save_processed_data(X_train, X_test, y_train, y_test)
    
    input_dim = X_train.shape[1]
    print(f"\n📊 Input dimension: {input_dim}")
    
    # Build model
    print("\n🏗️  Building ANN architecture...")
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)  # Output layer for regression
    ])
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    print("✓ Model architecture:")
    model.summary()
    
    # Train model
    print("\n📚 Training ANN...")
    early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=200,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0
    )
    print(f"✓ Training completed ({len(history.history['loss'])} epochs)")
    
    # Evaluate
    print("\n📈 TRAINING METRICS:")
    y_pred_train = model.predict(X_train, verbose=0).flatten()
    metrics_train = ModelEvaluator.evaluate_regression(y_train, y_pred_train)
    ModelEvaluator.print_metrics("ANN (Train)", metrics_train)
    
    print("\n📉 TEST METRICS:")
    y_pred_test = model.predict(X_test, verbose=0).flatten()
    metrics_test = ModelEvaluator.evaluate_regression(y_test, y_pred_test)
    ModelEvaluator.print_metrics("ANN (Test)", metrics_test)
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "ann_model.h5"
    model.save(model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    # Save training history
    history_dict = {
        'loss': history.history['loss'],
        'val_loss': history.history['val_loss'],
        'mae': history.history['mae'],
        'val_mae': history.history['val_mae']
    }
    joblib.dump(history_dict, models_dir / "ann_history.pkl")
    print(f"💾 Training history saved")
    
    return model, metrics_test


if __name__ == "__main__":
    train_ann()
    print("\n✅ ANN training completed!")
