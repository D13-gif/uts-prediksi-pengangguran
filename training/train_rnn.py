"""
Recurrent Neural Network with LSTM Training
Algorithm 3 of 5 for Unemployment Rate Prediction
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
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("ERROR: TensorFlow not installed. Install with: pip install tensorflow")


def reshape_for_lstm(X: np.ndarray, lookback: int = 5) -> np.ndarray:
    """Reshape data for LSTM input (samples, timesteps, features).
    
    Args:
        X: 2D array (n_samples, n_features)
        lookback: Number of timesteps
        
    Returns:
        3D array (n_samples, lookback, n_features)
    """
    if len(X) < lookback + 1:
        # If data is too small, just add a time dimension
        return X.reshape(X.shape[0], 1, X.shape[1])
    
    # Create sequences
    X_reshaped = []
    for i in range(len(X) - lookback):
        X_reshaped.append(X[i:i+lookback])
    
    return np.array(X_reshaped)


def train_rnn_lstm():
    """Train and save RNN/LSTM model."""
    
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow/Keras required for RNN/LSTM training")
    
    print("\n" + "="*60)
    print("ALGORITHM 3: RECURRENT NEURAL NETWORK (RNN/LSTM)")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor(data_dir="data")
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    preprocessor.save_processed_data(X_train, X_test, y_train, y_test)
    
    # Reshape for LSTM
    print("\n📊 Reshaping data for LSTM (lookback=5)...")
    lookback = 5
    X_train_lstm = reshape_for_lstm(X_train, lookback)
    X_test_lstm = reshape_for_lstm(X_test, lookback)
    
    # Adjust y to match reshaped X
    y_train_lstm = y_train[lookback:]
    y_test_lstm = y_test[lookback:]
    
    print(f"✓ X_train shape: {X_train_lstm.shape}")
    print(f"✓ X_test shape: {X_test_lstm.shape}")
    
    input_shape = (X_train_lstm.shape[1], X_train_lstm.shape[2])
    
    # Build model
    print("\n🏗️  Building RNN/LSTM architecture...")
    model = Sequential([
        LSTM(32, activation='relu', return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(16, activation='relu'),
        Dropout(0.2),
        Dense(8, activation='relu'),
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
    print("\n📚 Training RNN/LSTM...")
    early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    
    history = model.fit(
        X_train_lstm, y_train_lstm,
        validation_split=0.15,
        epochs=200,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0
    )
    print(f"✓ Training completed ({len(history.history['loss'])} epochs)")
    
    # Evaluate
    print("\n📈 TRAINING METRICS:")
    y_pred_train = model.predict(X_train_lstm, verbose=0).flatten()
    metrics_train = ModelEvaluator.evaluate_regression(y_train_lstm, y_pred_train)
    ModelEvaluator.print_metrics("RNN/LSTM (Train)", metrics_train)
    
    print("\n📉 TEST METRICS:")
    y_pred_test = model.predict(X_test_lstm, verbose=0).flatten()
    metrics_test = ModelEvaluator.evaluate_regression(y_test_lstm, y_pred_test)
    ModelEvaluator.print_metrics("RNN/LSTM (Test)", metrics_test)
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "rnn_lstm_model.h5"
    model.save(model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    # Save training history
    history_dict = {
        'loss': history.history['loss'],
        'val_loss': history.history['val_loss'],
        'mae': history.history['mae'],
        'val_mae': history.history['val_mae']
    }
    joblib.dump(history_dict, models_dir / "rnn_history.pkl")
    print(f"💾 Training history saved")
    
    return model, metrics_test


if __name__ == "__main__":
    train_rnn_lstm()
    print("\n✅ RNN/LSTM training completed!")
