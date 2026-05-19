"""
Main entry point for Unemployment Prediction Flask Application
"""
import os
from app import create_app

def main():
    app = create_app()
    return app

if __name__ == '__main__':
    app = main()
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    app.run(host=host, port=port, debug=False)