# Effect of GloVe Embedding Dimensionality on Short Text Classification of Disaster Tweets

**Author:** Jonathan S. Dela Cruz
**Course:** CSCI 282.06 Natural Language Processing
**School:** Ateneo de Manila University

---

## Notebooks

The main experiments are in `src/notebooks/`.

| Notebook | Description |
|---|---|
| `src/notebooks/notebook.ipynb` | Main experiment — Optuna hyperparameter search, training the GloVe + Transformer across all four dimensions (d=25, 50, 100, 200), and generating loss curve plots |
| `src/notebooks/tfidf_baseline.ipynb` | TF-IDF + Logistic Regression baseline |

---

## Source Code

### Transformer Components — `src/transformer/`

| File | Description |
|---|---|
| `src/transformer/attention.py` | Multi-head self-attention implementation |
| `src/transformer/transformer.py` | Transformer encoder block (Pre-LayerNorm, attention + feed-forward + residual) |
| `src/transformer/positional_encoding.py` | Sinusoidal and Learned positional encoding variants |

### Model — `src/model/`

| File | Description |
|---|---|
| `src/model/model.py` | Full model — embedding layer, positional encoding, stacked transformer blocks, masked mean pooling, and MLP classifier head |
| `src/model/train.py` | Training loop (one epoch) |
| `src/model/dataloader.py` | PyTorch DataLoader setup |

### Preprocessing — `src/preprocessing/`

| File | Description |
|---|---|
| `src/preprocessing/cleaning.py` | Tweet cleaning using ekphrasis (normalization, hashtag unpacking, contraction expansion, lowercasing) |
| `src/preprocessing/tokenizer.py` | Vocabulary building and GloVe embedding matrix construction |

---

## Data

| Path | Description |
|---|---|
| `data/train.csv` | Labeled disaster tweets dataset (7,613 samples) |
| `data/test.csv` | Unlabeled test set |
| `data/embeddings/` | GloVe Twitter 27B pretrained embeddings (25d, 50d, 100d, 200d) |

---

## Dependencies

```bash
pip install -r requirements.txt
```
