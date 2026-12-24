# EntitySentimentAnalyze

Entity-level sentiment analysis of tweets: given a tweet and a target entity
(game, brand, company), predict the sentiment towards that entity —
*Positive*, *Negative*, *Neutral* or *Irrelevant*.

Dataset: [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
(downloaded automatically via `kagglehub`).

## Contents

- `NLPcoursework.ipynb` — the full pipeline: data cleaning, a 70/15/15
  train/validation/test split of `twitter_training.csv` grouped by `Tweet ID`
  (no augmented copies of a tweet leak across subsets), EDA, a baseline and an
  entity-aware text preprocessor, TF-IDF + entity one-hot features, comparison of
  Logistic Regression, Multinomial Naive Bayes, Linear SVM and Random Forest on
  validation, final evaluation on the test set, fine-tuning of `vinai/bertweet-base`
  with an entity-aware tweet representation, and inference functions for new tweets.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Open `NLPcoursework.ipynb` in Jupyter / VS Code, select the `.venv` kernel and run all cells.
Required NLTK resources are downloaded in the first cell.

## PyTorch and CUDA

`PyTorch` is required for BERTweet and is installed by `requirements.txt`. CUDA is optional:
without an NVIDIA GPU the notebook runs on CPU; with an NVIDIA GPU it uses CUDA automatically
when PyTorch was installed with CUDA support.

A separate CUDA Toolkit installation is usually not required for a standard PyTorch CUDA wheel.
The NVIDIA driver must be installed and the PyTorch wheel must match the supported CUDA runtime.

Before training, run:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
```

If `torch.cuda.is_available()` is `False` and an NVIDIA GPU is available, install the appropriate
PyTorch CUDA build from https://pytorch.org/get-started/locally/ instead of relying only on the
generic PyTorch package.
