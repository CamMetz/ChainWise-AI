from transformers import pipeline

from risk_engine import assess_risk

# Hugging Face model repository
MODEL_ID = "CamMetz/chainwise-distilbert-supply-chain-v3"

# Load the fine-tuned classification model
classifier = pipeline(
    "text-classification",
    model=MODEL_ID,
    tokenizer=MODEL_ID,
    device=-1  # Use CPU; set to 0 if a CUDA GPU is available
)


def _check(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a non-empty incident description.")


def classify_incident(text):
    """
    Classify a supply chain incident.

    Returns:
        dict: Predicted category and confidence score.
    """
    _check(text)
    result = classifier(text, truncation=True)[0]
    return {
        "predicted_category": result["label"],
        "confidence": round(float(result["score"]), 4)
    }


def classify_incident_probabilities(text):
    """Return the probability of every category, e.g. {"Supplier Disruption": 0.41, ...}."""
    _check(text)
    scores = classifier(text, truncation=True, top_k=None)
    return {s["label"]: float(s["score"]) for s in scores}


def analyse_incident(text):
    """
    Classification + risk level + mitigation recommendations (for the Gradio app).

    Returns a dict with: category, confidence, risk_level, needs_review,
    out_of_scope, why (list of reasons), recommendations (list of actions).
    """
    return assess_risk(text, classify_incident_probabilities(text)).to_dict()


if __name__ == "__main__":
    example = (
        "A key supplier has reported a production shutdown, "
        "and the next shipment may be delayed by two weeks."
    )
    print(classify_incident(example))
    print(analyse_incident(example))
