# Transformer-Based Text Summarisation and Evaluation

## Overview

A comparison of two pretrained encoder–decoder Transformer models, BART and T5, for abstractive text summarisation using the CNN/DailyMail dataset.

## Models

- BART (`facebook/bart-large-cnn`)
- T5 (`google-t5/t5-base`)

## Methodology

- Random selection of 100 articles from the CNN/DailyMail test set.
- Text tokenisation and truncation to 512 tokens.
- Summary generation using beam search with four beams.
- Evaluation using ROUGE, BERTScore, compression ratio and generation time.

## Results

| Metric | BART | T5 |
|---|---:|---:|
| ROUGE-1 | 0.4206 | 0.3979 |
| ROUGE-2 | 0.1947 | 0.1778 |
| ROUGE-L | 0.2924 | 0.2794 |
| BERTScore | 0.8775 | 0.8714 |
| Compression Ratio | 11.62% | 10.62% |
| Generation Time (s) | 1.0483 | 1.2774 |

![Summarisation Evaluation](images/summarisation_evaluation.png)

BART achieved higher lexical and semantic similarity scores and approximately 18% lower mean generation time. T5 produced slightly shorter summaries.

These results are specific to the selected checkpoints, dataset sample and generation settings.

## Project Structure

- `notebooks/01_text_summarisation.ipynb` — Summary generation and qualitative comparison.
- `notebooks/02_summarisation_evaluation.ipynb` — Quantitative evaluation.
- `images/` — Evaluation figure.
- `results/` — Evaluation summary.

## Technologies

Python, PyTorch, Hugging Face Transformers, Hugging Face Datasets, ROUGE, BERTScore, Pandas and Matplotlib.

## Environment

- Python 3.11
- NVIDIA GeForce RTX 3060
- CUDA 12.8

## Usage

Install the dependencies listed in `requirements.txt` and run the Jupyter notebooks.