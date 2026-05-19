"""
Train all 5 ML models for unemployment prediction.
Run this script to train all models at once.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.train_linear import train_linear_regression
from training.train_ann import train_ann
from training.train_rnn import train_rnn_lstm
from training.train_kmeans import train_kmeans
from training.train_backpropagation import train_backpropagation


def main():
    print("\n" + "="*70)
    print(" TRAINING ALL 5 ML MODELS FOR UNEMPLOYMENT PREDICTION")
    print("="*70)
    
    models = [
        ("Linear Regression", train_linear_regression),
        ("ANN", train_ann),
        ("RNN/LSTM", train_rnn_lstm),
        ("K-Means", train_kmeans),
        ("Backpropagation", train_backpropagation),
    ]
    
    trained = []
    failed = []
    
    for name, train_fn in models:
        try:
            print(f"\n{'='*50}")
            print(f" TRAINING: {name}")
            print("="*50)
            train_fn()
            trained.append(name)
            print(f" SUCCESS: {name}")
        except Exception as e:
            print(f" FAILED: {name} - {e}")
            failed.append(name)
    
    print("\n" + "="*70)
    print(" TRAINING SUMMARY")
    print("="*70)
    print(f" Successful: {len(trained)}/5")
    for m in trained:
        print(f"  + {m}")
    if failed:
        print(f" Failed: {len(failed)}/5")
        for m in failed:
            print(f"  - {m}")
    
    return len(failed) == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)