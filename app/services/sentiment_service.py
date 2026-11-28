
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "distilroberta_sentiment" / "final_model"

MAX_LENGTH = 256


# ==========================================
# DEVICE CONFIGURATION
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# LOAD TRAINED MODEL AND TOKENIZER
# ==========================================

print("Loading SteamSense sentiment model...")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print(f"Sentiment model loaded successfully on {DEVICE}")


# ==========================================
# SENTIMENT PREDICTION
# ==========================================

def analyze_sentiment(review_text):

    if not isinstance(review_text, str) or not review_text.strip():
        raise ValueError("Please provide a valid game review.")

    # Tokenize review using the original training configuration
    inputs = tokenizer(
        review_text.strip(),
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    # Move inputs to the selected device
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Perform inference
    with torch.inference_mode():
        outputs = model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=-1)

    # Get predicted class
    predicted_id = int(torch.argmax(probabilities, dim=-1).item())

    # Get label from model configuration
    predicted_label = model.config.id2label[predicted_id]

    # Get confidence scores
    confidence_scores = {
        model.config.id2label[index]: round(
            float(probabilities[0][index].item()) * 100, 2
        )
        for index in range(len(probabilities[0]))
    }

    return {
        "sentiment": predicted_label,
        "confidence": confidence_scores[predicted_label],
        "probabilities": confidence_scores
    }
