# DomainStance

A stance detection system with out-of-domain (OOD) detection capabilities using fine-tuned transformer models.

## Overview

DomainStance is a machine learning project that detects the stance (favor, against) of text data across different domains. The system includes out-of-domain detection to identify when inputs fall outside the training distribution, making it robust for real-world applications.

## Features

- **Multi-Model Support**: BERT, DistilBERT, and RoBERTa transformer models
- **Out-of-Domain Detection**: Identifies text that doesn't fit the known domains
- **Fine-Tuned Models**: Pre-trained models optimized for stance detection tasks
- **Multiple Datasets**: Integration with SemEval2016 Task 6 and custom datasets
- **Comprehensive Evaluation**: Extensive validation and testing notebooks

## Project Structure

```
DomainStance/
├── Datasets/                    # Dataset files and results
│   ├── agentic_full_results_fixed.csv
│   ├── semeval2016_results_filtered.csv
│   ├── target_validation_results.csv
│   └── vast_test (1).csv
├── fine_tuned_bert_model/       # Fine-tuned BERT model
├── fine_tuned_distilbert_model/ # Fine-tuned DistilBERT model
├── fine_tuned_roberta_model/    # Fine-tuned RoBERTa model
├── Result_images/               # Visualization and result images
├── SemEval2016-Task6-raw-annotations-stance/  # Original SemEval dataset
├── Training_A_Model_on_PStance.ipynb     # Model training notebook
├── semi_eval.ipynb                        # Semi-evaluation notebook
├── target_validation.ipynb                # Target validation experiments
├── testing_vast.ipynb                     # VAST dataset testing
└── README.md                              # This file
```

## Datasets

The project uses several datasets:

- **SemEval2016 Task 6**: Standard benchmark for stance detection
- **Custom Datasets**: Various test sets for evaluation including VAST and agentic results
- **Target Validation**: Custom validation datasets

## Models

The project fine-tunes three transformer-based models:

1. **BERT** - Base transformer model with broad language understanding
2. **DistilBERT** - Lightweight variant of BERT for efficiency
3. **RoBERTa** - Improved BERT pre-training approach

All models are configured for stance classification tasks.

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd DomainStance
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training

Run the training notebook to fine-tune models:
```bash
jupyter notebook Training_A_Model_on_PStance.ipynb
```

### Evaluation

Evaluate models on different datasets:
- `target_validation.ipynb` - Validate against target domain
- `testing_vast.ipynb` - Test on VAST dataset
- `semi_eval.ipynb` - Semi-supervised evaluation

### Inference

Load a fine-tuned model:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "fine_tuned_bert_model"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
```

## Output Classes

The models classify text into three stance categories:
- **0**: Against
- **1**: Favor
- **2**: Neutral

## Results

Model evaluation results are stored in the `Datasets/` directory:
- `semeval2016_results_filtered.csv` - SemEval2016 results
- `target_validation_results.csv` - Validation set performance
- `agentic_full_results_fixed.csv` - Full evaluation results
- Visualizations in `Result_images/`

## Requirements

- Python 3.7+
- PyTorch
- Transformers (Hugging Face)
- Jupyter Notebook
- Pandas, NumPy, Scikit-learn

See `requirements.txt` for complete dependencies.

## Team

- **Sudharshan Paul**
- **Madhulatha**
- **Rakesh Babu**
- **Hemanth**

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## Acknowledgments

- Hugging Face Transformers library
- SemEval2016 Task 6 dataset creators
