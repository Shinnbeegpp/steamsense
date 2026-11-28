
from app.services.sentiment_service import analyze_sentiment

reviews = [
    "This game is amazing! I love the graphics and gameplay.",
    "This game is terrible. It crashes constantly and wastes my money.",
    "The game is okay, but it could be better."
]

for review in reviews:

    result = analyze_sentiment(review)

    print("\nReview:", review)
    print("Sentiment:", result["sentiment"])
    print("Confidence:", result["confidence"], "%")
    print("Probabilities:", result["probabilities"])
