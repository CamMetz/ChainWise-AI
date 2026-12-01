
from transformers import pipeline

# Hugging Face model repository
MODEL_ID = "CamMetz/chainwise-distilbert-supply-chain-v3"

# Load the fine-tuned classification model
classifier = pipeline(
    "text-classification",
    model=MODEL_ID,
    tokenizer=MODEL_ID,
    device=-1  # Use CPU; set to 0 if a CUDA GPU is available
)


def classify_incident(text):
    """
    Classify a supply chain incident.

    Args:
        text (str): Incident description.

    Returns:
        dict: Predicted category and confidence score.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a non-empty incident description.")

    result = classifier(text, truncation=True)[0]

    return {
        "predicted_category": result["label"],
        "confidence": round(float(result["score"]), 4)
    }


if __name__ == "__main__":
    example = (
        "A key supplier has reported a production shutdown, "
        "and the next shipment may be delayed by two weeks."
    )

    prediction = classify_incident(example)
    print(prediction)
