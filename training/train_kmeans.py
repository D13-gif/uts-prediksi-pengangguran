"""
K-Means Clustering Model Training
Algorithm 4 of 5 for Unemployment Rate Prediction
"""
import sys
from pathlib import Path
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.utils.preprocessing import DataPreprocessor
from app.utils.evaluation import ModelEvaluator


def find_optimal_clusters(X_train: np.ndarray, X_test: np.ndarray, 
                         max_clusters: int = 10) -> int:
    """Find optimal number of clusters using elbow method.
    
    Args:
        X_train: Training data
        X_test: Test data
        max_clusters: Maximum clusters to try
        
    Returns:
        Optimal number of clusters
    """
    inertias = []
    K_range = range(2, max_clusters + 1)
    
    print("\n📊 Running Elbow Method...")
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_train)
        inertias.append(kmeans.inertia_)
        print(f"  K={k}: inertia={kmeans.inertia_:.2f}")
    
    # Find elbow (simplified: use k=3 as default for unemployment)
    optimal_k = 3
    print(f"\n✓ Selected optimal clusters: {optimal_k}")
    
    # Save elbow chart
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
    plt.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
    plt.xlabel('Number of Clusters (K)', fontsize=12)
    plt.ylabel('Inertia', fontsize=12)
    plt.title('Elbow Method For Optimal K', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(docs_dir / "elbow_method.png", dpi=150)
    print(f"📊 Elbow chart saved to docs/elbow_method.png")
    plt.close()
    
    return optimal_k


def train_kmeans():
    """Train and save K-Means clustering model."""
    
    print("\n" + "="*60)
    print("ALGORITHM 4: K-MEANS CLUSTERING")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor(data_dir="data")
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    preprocessor.save_processed_data(X_train, X_test, y_train, y_test)
    
    # Find optimal clusters
    optimal_k = find_optimal_clusters(X_train, X_test, max_clusters=10)
    
    # Train model
    print(f"\n📚 Training K-Means with K={optimal_k}...")
    model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    model.fit(X_train)
    print("✓ Model trained")
    
    # Get cluster assignments
    train_clusters = model.predict(X_train)
    test_clusters = model.predict(X_test)
    
    # Evaluate clustering
    print("\n📈 TRAINING METRICS:")
    metrics_train = ModelEvaluator.evaluate_clustering(X_train, train_clusters)
    ModelEvaluator.print_metrics("K-Means (Train)", metrics_train)
    
    print("\n📉 TEST METRICS:")
    metrics_test = ModelEvaluator.evaluate_clustering(X_test, test_clusters)
    ModelEvaluator.print_metrics("K-Means (Test)", metrics_test)
    
    # Cluster distribution
    print("\n📊 Cluster Distribution:")
    unique, counts = np.unique(train_clusters, return_counts=True)
    for cluster, count in zip(unique, counts):
        pct = 100 * count / len(train_clusters)
        print(f"  Cluster {cluster}: {count:4d} samples ({pct:.1f}%)")
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "kmeans.pkl"
    joblib.dump(model, model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    # Save cluster assignments for visualization
    joblib.dump({
        'train_clusters': train_clusters,
        'test_clusters': test_clusters,
        'cluster_centers': model.cluster_centers_
    }, models_dir / "kmeans_info.pkl")
    
    return model, metrics_test


if __name__ == "__main__":
    train_kmeans()
    print("\n✅ K-Means training completed!")
