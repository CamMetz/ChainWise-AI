
# ChainWise AI - Data Preparation

## 1. Objective

The objective of data preparation is to provide reliable
structured datasets for supply chain risk analysis and
a labelled natural-language dataset for incident classification.

## 2. Data Sources

### DataCo Smart Supply Chain Dataset

- Source: Mendeley Data
- URL: https://data.mendeley.com/datasets/8gx2fvg2k6/5
- License: CC BY 4.0
- Original observations: 180,519
- Original variables: 53
- Final observations: 180,519
- Final variables: 17

### Logistics Disruption Archive

- Source: Hugging Face
- URL: https://huggingface.co/datasets/scm-resilience-data/logistics-disruption-archive
- License: CC0 1.0
- Original observations: 2,000
- Final observations: 1,000
- Variables: 6
- Nature: Simulated data

### GMRID v3

- Source: Hugging Face, SiliconBench/GMRID
- License: Unclear

The dataset was excluded because reuse permissions
could not be established.

### Incident Classification Dataset

- Source: Original AI-generated synthetic scenarios
- Initial observations: 450
- Final observations: 411
- Variables: 7
- Classification categories: 5

## 3. Data Cleaning

### DataCo

- Examined missing values and duplicate observations.
- Removed personal and identifying information.
- Removed irrelevant and redundant variables.
- Excluded variables that could introduce data leakage.
- Converted order dates into temporal features.
- Selected 16 potential predictive features and one target.
- Retained all original observations.

### Logistics Disruption Archive

- Removed 1,000 exact duplicate observations.
- Examined missing values and numerical ranges.
- Analysed disruption categories and correlations.
- Retained 1,000 unique simulated scenarios.

### Incident Classification

- Generated 450 original synthetic descriptions.
- Defined five supply chain risk categories.
- Verified missing values, duplicates and label consistency.
- Analysed class distribution and text lengths.
- Applied TF-IDF and cosine similarity analysis.
- Conducted a second AI-assisted label review.
- Excluded 39 potentially ambiguous descriptions.
- Retained 411 labelled descriptions.

## 4. Classification Taxonomy

0 - Supplier Disruption
1 - Transportation Delay
2 - Inventory Shortage
3 - Demand/Supply Disruption
4 - No Significant Risk

The classification methodology prioritizes the primary
cause of an incident when multiple risks are present.

## 5. Data Quality

The final classification dataset contains:

- Supplier Disruption: 90
- Transportation Delay: 83
- Inventory Shortage: 74
- Demand/Supply Disruption: 75
- No Significant Risk: 89

The original synthetic dataset had a maximum TF-IDF
cosine similarity of 0.312, below the selected
threshold of 0.65.

## 6. Limitations

- DataCo observations represent records rather than
  necessarily unique orders.
- DataCo business insights indicate associations,
  not causal relationships.
- The Logistics Disruption Archive contains simulated data.
- The classification descriptions are entirely synthetic.
- Synthetic descriptions may not fully reflect real-world
  language, ambiguity or operational complexity.
- Label validation was predominantly AI-assisted,
  rather than independently performed by humans.
- Lexical similarity analysis does not guarantee
  semantic diversity.
- Independent human-written test scenarios are recommended
  to evaluate model generalization.

## 7. Use of AI Tools

ChatGPT assisted with Python code generation, data
exploration, documentation, synthetic scenario generation
and label review.

The generated code was executed in Google Colab
and its outputs were examined.

AI assistance also revealed discrepancies between
the originally proposed datasets and the actual
requirements of natural-language classification.

Potentially ambiguous synthetic examples were excluded
rather than treated as reliable ground truth.

## 8. Intended Dataset Usage

DataCo:
Supplementary delivery risk analysis and potential
future predictive modelling.

Logistics Disruption Archive:
Supplementary exploratory supply chain analysis.

Incident Classification:
Fine-tuning and validation of the DistilBERT classifier.

Independent test observations must remain separate
from training and model selection.

## 9. Reproducibility

The data_cleaning.ipynb notebook documents the
preparation pipeline.

Original data, cleaned datasets, label review files
and documentation are maintained separately.
