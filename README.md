# Entity Sentiment Analysis

EntitySentimentAnalyze is an NLP project for predicting the sentiment expressed about a
specific entity in a tweet. Given a tweet and an entity name, the system classifies the
relationship as **Positive**, **Negative**, or **Neutral**.

The project includes:

- Classical TF-IDF baselines and entity-aware text features
- A fine-tuned `vinai/bertweet-base` transformer
- An interactive Streamlit application
- A manipulation-language detector based on emotion probabilities and rhetorical cues
- Saved predictions, model metrics, training history, and evaluation artifacts

## Dataset

The project uses the
[Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
dataset from Kaggle. Data is split into 70% training, 15% validation, and 15% test sets
(41,380 / 8,499 / 8,590 rows).

The split is grouped by Tweet ID so that augmented copies of the same tweet do not leak
between subsets. The notebook is the complete training and evaluation pipeline.

## Streamlit Application

Run the web application:

```bash
streamlit run app.py
```

The interface provides:

- Entity sentiment prediction with fine-tuned BERTweet
- Comparison with TF-IDF baseline and entity-aware TF-IDF models
- Test-set metrics and confusion matrices
- Prediction-error inspection
- Emotion and manipulation analysis
- Rhetorical cue inspection
- Comparison with two additional manipulation detectors
- Local model loading status and BERTweet self-checks

Set a custom model directory from the sidebar or before starting the app:

```bash
# Windows PowerShell
$env:SAVED_MODELS_DIR="C:\path\to\saved_models"
streamlit run app.py

# Windows CMD
set SAVED_MODELS_DIR=C:\path\to\saved_models
streamlit run app.py
```

## Installation

Python 3.10 or later is recommended. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux or macOS
source .venv/bin/activate
```

Install the packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Required NLTK resources are downloaded by the preprocessing module and notebook when
they are first needed.

## Training and Evaluation

Open `NLPcoursework_BERTweet3.ipynb` in Jupyter or VS Code, select the project virtual
environment as the kernel, and run all cells.

The notebook covers:

- Dataset cleaning and Tweet ID-based splitting
- Exploratory data analysis
- Baseline and entity-aware preprocessing
- TF-IDF and entity one-hot features
- Logistic Regression, Multinomial Naive Bayes, Linear SVM, and Random Forest
- Fine-tuning BERTweet for entity-aware tweet classification
- Test-set evaluation and error analysis
- Manipulation-detector training and threshold tuning
- Export of trained models and evaluation files

The saved artifacts are already included in `saved_models/`, so the application can run
without retraining.

## Results

Test-set performance for the saved sentiment models:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF baseline: Logistic Regression | 62.81% | 61.99% |
| Entity-aware TF-IDF: Logistic Regression | 64.45% | 63.39% |
| Entity-aware TF-IDF: Random Forest | 65.45% | 64.06% |
| Fine-tuned BERTweet | 72.76% | 72.08% |

Fine-tuned BERTweet also achieved 74.55% validation accuracy and 74.02% validation macro-F1.
The training history shows the best validation macro-F1 at epoch 2.

Detailed reports, confusion matrices, and per-tweet predictions are available in
`saved_models/metrics.json` and `saved_models/test_predictions.csv`.

## Manipulation Detection

The manipulation detector combines:

- Seven emotion probabilities from
  `j-hartmann/emotion-english-distilroberta-base`
- Rule-based detection of name-calling, fear and urgency, bandwagon language,
  absolutism, calls to action, conspiracy framing, shouting, and repeated punctuation
- A threshold decision layer that first applies calm, fear, outrage, pressure,
  short-text, and combined-score rules

The saved threshold configuration reached 87.5% accuracy and 87.3% macro-F1 on the
control set. Comparison outputs and test predictions are stored under
`saved_models/manipulation/`.

## Project Structure

```text
EntitySentimentAnalyze/
├── app.py                              # Streamlit interface
├── manipulation.py                     # Emotion and manipulation classifiers
├── preprocessing.py                    # Shared notebook/app preprocessing
├── NLPcoursework_BERTweet3.ipynb       # Training and evaluation notebook
├── requirements.txt                    # Python dependencies
├── saved_models/
│   ├── metrics.json                    # Sentiment model metrics
│   ├── test_predictions.csv            # Saved test predictions
│   ├── bertweet_entity_sentiment/      # Fine-tuned BERTweet artifacts
│   ├── tfidf/                          # TF-IDF vectorizers and models
│   └── manipulation/                   # Detector model and evaluation outputs
└── README.md
```

## PyTorch and GPU Support

PyTorch and Transformers are included in `requirements.txt`. CUDA is optional:

- With a compatible NVIDIA GPU and CUDA-enabled PyTorch, BERTweet uses CUDA automatically.
- On Apple Silicon, MPS is used when available.
- Otherwise, the application falls back to CPU.

A separate CUDA Toolkit installation is usually unnecessary when using a standard
PyTorch CUDA wheel. An NVIDIA driver is still required, and the PyTorch build must match
the installed CUDA environment.

Check the local setup:

```python
import torch

print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
```

To force BERTweet to run on CPU, enable **BERTweet on CPU only** in the Streamlit sidebar.

## Reproducibility

- A fixed random seed of 42 is used for the BERTweet training configuration.
- The project groups the dataset by Tweet ID before splitting.
- Preprocessing is implemented in `preprocessing.py` and kept in sync with the notebook.
- BERTweet and TF-IDF predictions are validated against saved test predictions in the app.

Model package versions can affect deserialization and predictions. If scikit-learn reports
a version mismatch, recreate the environment from `requirements.txt`.

## Limitations

- Sentiment predictions do not guarantee correct interpretation of sarcasm or context outside
  the training dataset.
- Manipulation detection is experimental and should not be treated as a fact-check or a
  definitive measure of intent.
- Downloading Hugging Face models for the first time requires network access and sufficient
  disk space.
