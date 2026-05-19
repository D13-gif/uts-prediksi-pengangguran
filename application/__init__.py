"""
Unemployment Prediction Application Factory
"""
import logging
from flask import Flask

logger = logging.getLogger(__name__)

def create_app():
    app = Flask(__name__, template_folder='templates', static_folder='static')
    
    app.config['SECRET_KEY'] = 'your-secret-key-here'
    app.config['JSON_SORT_KEYS'] = False
    
    _configure_logging(app)
    _register_blueprints(app)
    _initialize_services(app)
    
    app.logger.info('Application initialized')
    return app

def _configure_logging(app):
    log_level = logging.INFO
    handler = logging.StreamHandler()
    handler.setLevel(log_level)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    app.logger.addHandler(handler)
    app.logger.setLevel(log_level)

def _register_blueprints(app):
    from application.routes import main_bp
    app.register_blueprint(main_bp)

def _initialize_services(app):
    try:
        from application.services.model_service import ModelService
        from application.services.data_service import DataService
        
        app.model_service = ModelService()
        app.data_service = DataService()
        app.logger.info('Services initialized')
    except Exception as e:
        app.logger.error(f'Failed to initialize services: {e}')