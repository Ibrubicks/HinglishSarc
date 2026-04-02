# mBERT Baseline for Hinglish Sarcasm Detection

Clean baseline without data leakage. Expected F1: **70-78%**

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run training
python train_mbert_baseline.py

# 3. Check results
cat results.json
```

**Runtime:** 20-40 min (GPU) or 2-4 hours (CPU)

## What You Get

- **Model:** `mbert_baseline_model/` (trained checkpoint)
- **Metrics:** `results.json` (test F1, accuracy, etc.)

## Dataset

- **File:** `sarcasm_clean_dedup.csv`
- **Samples:** 8,946 unique Hinglish texts
- **Split:** 70% train / 15% val / 15% test (stratified)
- **Cleaned:** Removed hashtags (#sarcasm), mentions, URLs, duplicates

## Configuration

Edit these in `train_mbert_baseline.py` if needed:

```python
BATCH_SIZE   = 32    # Reduce to 16 or 8 if GPU memory error
EPOCHS       = 5
LR           = 2e-5
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| CUDA out of memory | Set `BATCH_SIZE = 16` or `8` |
| CPU too slow | Normal, leave overnight or use Google Colab |
| Missing packages | `pip install torch transformers scikit-learn pandas` |

## Expected Output

```
Epoch 5/5 | Train F1: 0.xxxx | Val F1: 0.xxxx
TEST RESULTS:
  Macro F1: 0.7xxx    <-- Record this number
```

This F1 is your **baseline** for Phase 2 (emotion model).
