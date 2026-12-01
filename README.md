# ChainWise AI

## AI-Powered Supply Chain Risk Management Assistant

ChainWise AI is an AI-powered assistant designed to help identify and understand supply chain risks. The project combines incident classification and Retrieval-Augmented Generation (RAG) to support supply chain risk analysis.

## Project Objectives

The assistant aims to:

- Classify supply chain incidents into five risk categories.
- Answer supply chain risk management questions using a document retrieval system.
- Provide answers supported by relevant sources and citations.
- Suggest potential mitigation strategies.
- Avoid generating unsupported answers when the available information is insufficient.

## System Architecture

The project combines two AI components:

### 1. Incident Classification

A fine-tuned DistilBERT model classifies incident descriptions into five categories:

| Label ID | Category |
|---|---|
| 0 | Supplier Disruption |
| 1 | Transportation Delay |
| 2 | Inventory Shortage |
| 3 | Demand/Supply Disruption |
| 4 | No Significant Risk |

The classification model was fine-tuned using a labelled dataset of 411 synthetic incident descriptions. The training dataset was augmented with 50 additional synthetic examples.

### 2. Retrieval-Augmented Generation (RAG)

The RAG component retrieves relevant information from a collection of supply chain risk management documents and uses it to support answers with citations.

**RAG documentation and implementation:** [To be completed by the RAG team]

## Fine-Tuning Results

The following results were obtained on the 83-example validation set:

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| DistilBERT V1 | 77.11% | 0.7694 |
| DistilBERT V2 | 84.34% | 0.8372 |
| DistilBERT V3 | 87.95% | 0.8792 |
| TF-IDF + Logistic Regression | 84.34% | 0.8440 |
| ChatGPT prompt baseline | 100.00% | 1.0000 |

The ChatGPT result corresponds to a prompt-based baseline evaluated on the same validation examples. It is not a fine-tuned model.

These results are preliminary validation results. Final performance must be assessed using an independent test dataset.

## Repository Structure

```text
ChainWise-AI/
├── README.md
├── requirements.txt
├── notebooks/
│   └── fine_tuning_distilbert.ipynb
├── src/
│   └── predict.py
├── data/
│   └── README.md
└── results/
    ├── model_comparison.csv
    └── classification_report_v3.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/CamMetz/ChainWise-AI.git
cd ChainWise-AI
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Model Access

The fine-tuned DistilBERT V3 model will be available on Hugging Face:

https://huggingface.co/TON_USERNAME/chainwise-distilbert-supply-chain-v3

## Demo

The interactive Gradio application will be available here:

https://huggingface.co/TON_USERNAME/chainwise-distilbert-supply-chain-v3

## Team Contributions

- **Tiphaine:** Dataset collection, cleaning and preparation.
- **Camille:** Fine-tuning and incident classification.
- **Apolline:** RAG development, document retrieval and citations.
- **Juliette:** Model evaluation, testing and risk recommendation logic.
- **Alix:** Gradio interface, system integration and Hugging Face deployment.

## Limitations

- The incident classification dataset is relatively small and contains synthetic examples.
- Validation results do not guarantee generalisation to real-world incidents.
- An independent test dataset is required for final performance evaluation.
- The model may confuse incidents with overlapping causes or consequences.
- Risk recommendations should be interpreted as decision-support suggestions, not guaranteed predictions.

## Project Status

Work in progress. The classification component has been fine-tuned and evaluated on a validation set. RAG integration, independent testing and final deployment are ongoing.

## Incident Classification Usage

The fine-tuned DistilBERT model is available on Hugging Face Hub.

The classification script is located in `src/predict.py`.

It returns:
- The predicted incident category.
- The model confidence score.

Example:

```python
from src.predict import classify_incident

result = classify_incident(
    "A supplier has stopped production following a factory shutdown."
)

print(result)

## Acknowledgements

This project was developed as part of an academic AI project on supply chain risk management.
