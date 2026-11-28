
from flask import Blueprint, render_template, request, jsonify
import logging

from app.services.sentiment_service import analyze_sentiment

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def home():
    return render_template("index.html")


@main_bp.route("/api/analyze-sentiment", methods=["POST"])
def sentiment_analysis():

    data = request.get_json(silent=True) or {}
    review = data.get("review", "")

    try:
        result = analyze_sentiment(review)

        return jsonify({
            "success": True,
            "result": result
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:
        logging.exception("Sentiment analysis failed")

        return jsonify({
            "success": False,
            "error": "An unexpected error occurred during analysis."
        }), 500
