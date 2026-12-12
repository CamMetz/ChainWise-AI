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

The original classification dataset contains 411 labelled incident descriptions. The V4 training dataset combines the 328 examples in the original training split with 125 additional synthetic examples that were manually reviewed, giving 453 training examples. The validation set contains 83 examples and was kept unchanged during the V4 training process.

**Latest model:** [DistilBERT V4 on Hugging Face](https://huggingface.co/CamMetz/chainwise-distilbert-supply-chain-v4)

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
| **DistilBERT V4** | **90.36%** | **0.9024** |
| TF-IDF + Logistic Regression | 84.34% | 0.8440 |
| ChatGPT prompt baseline | 100.00% | 1.0000 |

The ChatGPT result corresponds to a prompt-based baseline evaluated on the same validation examples. It is not a fine-tuned model, and its evaluation protocol differs from the fine-tuning experiments.

V4 achieved 75 correct predictions out of 83 validation examples. These are development and validation results, not an independent estimate of real-world performance.

The V4 validation results show that Inventory Shortage remains the most challenging category for the classifier.

Detailed results are available in:
- `results/classification_report_v4.txt`
- `results/model_comparison.csv`

An independent evaluation is required to assess generalisation.

## Repository Structure

```text
ChainWise-AI/
├── README.md
├── requirements.txt
├── notebooks/
│   └── ChainWise_Fine_Tuning_V4.ipynb
├── data/
│   ├── train_dataset_v4.csv
│   ├── validation_dataset_v4.csv
│   └── README.md
├── src/
│   ├── predict.py
│   └── risk_engine.py
└── results/
    ├── model_comparison.csv
    └── classification_report_v4.txt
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

The latest fine-tuned classification model, DistilBERT V4, is available on Hugging Face Hub:

https://huggingface.co/CamMetz/chainwise-distilbert-supply-chain-v4

Model ID:

`CamMetz/chainwise-distilbert-supply-chain-v4`

## Demo

The interactive Gradio application will be made available through Hugging Face Spaces.

**Demo link:** To be added once the application is deployed.

## Team Contributions

- **Tiphaine:** Dataset collection, cleaning and preparation.
- **Camille:** Fine-tuning and incident classification.
- **Apolline:** RAG development, document retrieval and citations.
- **Juliette:** Model evaluation, testing and risk recommendation logic.
- **Alix:** Gradio interface, system integration and Hugging Face deployment.

## Limitations

- The incident classification dataset is relatively small and contains synthetic examples.
- The V4 training dataset includes 125 additional synthetic examples that were manually reviewed.
- Validation results do not guarantee generalisation to real-world incidents.
- The validation dataset was reused during model development and is not an independent test set.
- An independent test dataset is required for final performance evaluation.
- The model may confuse incidents with overlapping causes or consequences.
- Model confidence scores are not calibrated probabilities.
- Risk recommendations should be interpreted as decision-support suggestions, not guaranteed predictions.

## Project Status

The incident classification component has been fine-tuned through several iterations, with V4 currently published on Hugging Face Hub.

The V4 model has been tested for successful loading and basic prediction functionality. Independent evaluation, RAG integration and final Gradio deployment are ongoing.

## Incident Classification Usage

The fine-tuned DistilBERT V4 model can be loaded directly from Hugging Face using the Transformers library:

```python
from transformers import pipeline

MODEL_ID = "CamMetz/chainwise-distilbert-supply-chain-v4"

classifier = pipeline(
    "text-classification",
    model=MODEL_ID,
    tokenizer=MODEL_ID
)

result = classifier(
    "A supplier has stopped production following a factory shutdown.",
    truncation=True
)

print(result)
```

The classifier returns:
- The predicted incident category.
- A model score associated with the prediction.

## Acknowledgements

This project was developed as part of an academic AI project on supply chain risk management.
