"""
Main routes for the Unemployment Prediction Application
"""
from flask import Blueprint, render_template, request, jsonify, current_app
import numpy as np
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def home():
    return render_template('index.html')

@main_bp.route('/predict')
def predict_page():
    return render_template('predict.html')

@main_bp.route('/comparison')
def comparison():
    return render_template('comparison.html')

@main_bp.route('/eda')
def eda():
    return render_template('eda.html')

@main_bp.route('/about')
def about():
    return render_template('about.html')

@main_bp.route('/api/model-comparison', methods=['GET'])
def model_comparison_api():
    """API endpoint for model comparison metrics."""
    try:
        model_service = current_app.model_service
        data_service = current_app.data_service
        
        X_test, y_test = data_service.get_test_data()
        
        # X_test is already scaled, don't apply scaler again
        X_test_scaled = X_test
        
        models = []
        model_names = {
            'linear_regression': 'Linear Regression',
            'ann': 'ANN',
            'rnn': 'RNN/LSTM',
            'backpropagation': 'Backpropagation',
            'kmeans': 'K-Means'
        }
        
        for key, name in model_names.items():
            model = model_service.models.get(key)
            if model is None:
                continue
            
            if key == 'kmeans':
                try:
                    cluster_counts = {}
                    for c in model.predict(X_test_scaled):
                        cluster_counts[str(c)] = cluster_counts.get(str(c), 0) + 1
                    models.append({
                        'name': name,
                        'type': 'clustering',
                        'n_clusters': len(cluster_counts),
                        'cluster_distribution': cluster_counts
                    })
                except Exception:
                    pass
                continue
            
            try:
                y_pred = model.predict(X_test_scaled)
                mae = float(np.mean(np.abs(y_test - y_pred)))
                rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))
                ss_res = np.sum((y_test - y_pred) ** 2)
                ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
                r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
                
                mask = y_test != 0
                mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100) if np.any(mask) else 0.0
                
                models.append({
                    'name': name,
                    'type': 'regression',
                    'mae': round(mae, 4),
                    'rmse': round(rmse, 4),
                    'r2': round(r2, 4),
                    'mape': round(mape, 2)
                })
            except Exception as e:
                logger.error(f'Metrics error for {name}: {e}')
        
        return jsonify({
            'success': True,
            'data': {'models': models}
        })
    except Exception as e:
        logger.error(f'Model comparison error: {e}')
        return jsonify({'success': False, 'error': str(e)}), 500

@main_bp.route('/api/loss-ann', methods=['GET'])
def loss_ann_api():
    """API endpoint for ANN training loss curve."""
    try:
        model_service = current_app.model_service
        history = model_service.history.get('ann', {})
        
        return jsonify({
            'success': True,
            'data': {
                'train_loss': history.get('loss', [])[-50:] if history.get('loss') else [],
                'val_loss': history.get('val_loss', [])[-50:] if history.get('val_loss') else [],
                'train_mae': history.get('mae', [])[-50:] if history.get('mae') else [],
                'val_mae': history.get('val_mae', [])[-50:] if history.get('val_mae') else [],
                'epochs': list(range(1, len(history.get('loss', [])) + 1))
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@main_bp.route('/api/loss-rnn', methods=['GET'])
def loss_rnn_api():
    """API endpoint for RNN/LSTM training loss curve."""
    try:
        model_service = current_app.model_service
        history = model_service.history.get('rnn', {})
        
        return jsonify({
            'success': True,
            'data': {
                'train_loss': history.get('loss', [])[-50:] if history.get('loss') else [],
                'val_loss': history.get('val_loss', [])[-50:] if history.get('val_loss') else [],
                'epochs': list(range(1, len(history.get('loss', [])) + 1))
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@main_bp.route('/api/kmeans-cluster', methods=['GET'])
def kmeans_cluster_api():
    """API endpoint for K-Means clustering visualization."""
    try:
        data_service = current_app.data_service
        model_service = current_app.model_service
        kmeans_info = model_service.get_kmeans_info()
        
        X_test, _ = data_service.get_test_data()
        
        return jsonify({
            'success': True,
            'data': {
                'train_clusters': kmeans_info.get('train_clusters', []),
                'test_clusters': kmeans_info.get('test_clusters', []),
                'cluster_centers': kmeans_info.get('cluster_centers', [])
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@main_bp.route('/api/eda-summary', methods=['GET'])
def eda_summary_api():
    """API endpoint for EDA summary."""
    try:
        data_service = current_app.data_service
        
        dataset_stats = data_service.get_dataset_stats()
        correlation = data_service.get_correlation_matrix()
        distribution = data_service.get_distribution_data()
        missing = data_service.get_missing_values()
        feature_importance = data_service.get_feature_importance()
        
        return jsonify({
            'success': True,
            'data': {
                'dataset_stats': dataset_stats,
                'correlation': correlation,
                'distribution': distribution,
                'missing_values': missing,
                'feature_importance': feature_importance
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@main_bp.route('/api/analytics', methods=['GET'])
def analytics_api():
    try:
        model_service = current_app.model_service
        data_service = current_app.data_service
        
        X_test, y_test = data_service.get_test_data()
        
        if model_service.scaler is not None:
            X_test_scaled = model_service.scaler.transform(X_test)
        else:
            X_test_scaled = X_test
        
        all_metrics = {}
        from application.utils.evaluation import ModelEvaluator
        
        for model_name, model in model_service.models.items():
            if model_name == 'kmeans':
                continue
            try:
                pred = model.predict(X_test_scaled)
                mae = float(np.mean(np.abs(y_test - pred)))
                rmse = float(np.sqrt(np.mean((y_test - pred) ** 2)))
                ss_res = np.sum((y_test - pred) ** 2)
                ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
                r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
                all_metrics[model_name] = {'mae': mae, 'rmse': rmse, 'r2': r2}
            except Exception as e:
                logger.error(f'Metrics error for {model_name}: {e}')
        
        return jsonify({'success': True, 'data': {'all_metrics': all_metrics, 'dataset_stats': data_service.get_dataset_stats()}})
        
    except Exception as e:
        logger.error(f'Analytics error: {e}')
        return jsonify({'success': False, 'error': str(e)}), 500