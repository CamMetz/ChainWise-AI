# Fine-Tuning – Incident Classification

## Overview

This folder contains the notebook used to fine-tune and evaluate the DistilBERT model for supply chain incident classification.

## Notebook

**`fine_tuning_distilbert.ipynb`**

The notebook includes:

1. Dataset loading and verification.
2. Training and validation split.
3. Text tokenization.
4. DistilBERT V1 fine-tuning.
5. DistilBERT V2 fine-tuning.
6. Training data augmentation and DistilBERT V3 fine-tuning.
7. Model evaluation and comparison.
8. Final model saving.

## Dataset

The classification dataset contains 411 labelled synthetic incident descriptions and five categories.

The notebook uses:

- `incident_classification_dataset.csv`

The dataset must be available in the notebook's working directory before execution.

## Environment

The notebook was developed using Google Colab with a Tesla T4 GPU.

Main libraries:

- Python
- PyTorch
- Transformers
- Datasets
- Scikit-learn
- Evaluate

## Best Validation Results

DistilBERT V3 achieved:

- Accuracy: 87.95%
- Weighted F1-score: 0.8792

These results were obtained on an 83-example validation set and should not be considered final test results.

## Reproducibility

The notebook uses a fixed random seed (`42`) for the training/validation split and model training.

An independent test dataset is required for final evaluation.
