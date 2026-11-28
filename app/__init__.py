
from flask import Flask


def create_app():
    app = Flask(__name__)

    # Application configuration
    app.config["SECRET_KEY"] = "steamsense-development-key"

    # Register application routes
    from app.routes.main import main_bp
    app.register_blueprint(main_bp)

    return app
