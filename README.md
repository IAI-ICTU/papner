
## 📁 Structure

```
NER_code/
│
├── NER BERT.ipynb          # NER model using BERT or BERT-CRF
├── NER CRF.ipynb           # NER model using CRF
│
└── dataset/
    ├── train_data.txt      # Training data
    ├── dev_data.txt        # Validation data
    ├── test_data.txt       # Test data
    ├── entity2id.json      # Entity label → ID mapping
    ├── id2entity.json      # ID → entity label mapping
    └── example result.json # Sample output format
```

---

## 📌 Introduction

Named Entity Recognition (NER) is a sequence labeling task that identifies and classifies named entities (such as person names, locations, organizations, etc.) in text.

This project implements and compares two approaches:

| Approach | Description |
|----------|-------------|
| **NER CRF** | A traditional model based on Conditional Random Field with hand-crafted features |
| **NER BERT** | A deep learning model based on the Transformer architecture (BERT), fine-tuned for NER |
| **NER BERT-CRF** | A deep learning model combining the Transformer Architecture (BERT) and CRF, refined for NER. |

---

## 🗂️ Dataset

Data is stored in the `dataset/` folder following the standard BIO/IOB format:
Word POS chunking entity_label nested_entity_label
```
Một M B-NP B-SL O
bộ N I-NP I-SL O
hồ_sơ N I-NP I-SL O
gồm V B-VP O O
báo_cáo N B-NP O O
tổng N I-NP O O
kết V B-VP O O
và Cc O O O
báo_cáo N B-NP O O
tóm_tắt V B-VP O O
kết_quả V I-VP O O
thực_hiện A O O O
nhiệm V B-VP O O
vụ N B-NP O O
môi N I-NP O O
trường N I-NP O O
, CH O O O
các L O O O
sản_phẩm N B-NP O O
của E B-PP O O
nhiệm V B-VP O O
vụ N B-NP O O
. CH O O O

```

- **`train_data.txt`**: Training split
- **`dev_data.txt`**: Validation split used during training
- **`test_data.txt`**: Final evaluation split
- **`entity2id.json`**: Dictionary mapping label → integer ID
- **`id2entity.json`**: Dictionary mapping integer ID → label
- **`example result.json`**: Example of the expected output format

---

## 🚀 Getting Started

### Requirements

pytorch 
transformers
nervaluate 
pytorch-crf

### Running the Notebooks

1. **Start Jupyter Notebook:**

```bash
jupyter notebook
```

2. **Open and run the notebooks in order:**

   - `NER CRF.ipynb` — CRF model (fast, CPU-friendly)
   - `NER BERT.ipynb` — BERT model (GPU recommended)

---

## 🔬 Notebook Descriptions

### 1. `NER CRF.ipynb` — CRF Model

Uses the `sklearn_crfsuite` library to build a classic NER model.

**Pipeline:**
1. Load and preprocess data from `dataset/`
2. Extract handcrafted features per token (word shape, position, surrounding words, etc.)
3. Train the CRF model
4. Evaluate on `dev` and `test` splits using F1-score
5. Export prediction results

### 2. `NER BERT.ipynb` — BERT Model

Uses the Hugging Face `transformers` library to fine-tune a BERT model for NER.

**Pipeline:**
1. Load and tokenize data using the BERT tokenizer
2. Align BIO labels with subword tokens
3. Fine-tune BERT with a token classification head
4. Evaluate on `dev` and `test` splits using F1-score (seqeval)
5. Save the model and export results

---

## 📊 Evaluation

Both models are evaluated using standard NER metrics — **Precision**, **Recall**, and **F1-score** — computed per entity type and overall on the test set.

### Metrics

| Metric | Description |
|--------|-------------|
| **Precision** | Fraction of predicted entities that are correct |
| **Recall** | Fraction of ground-truth entities that were found |
| **F1-score** | Harmonic mean of Precision and Recall (primary metric) |

### Evaluation Schema

Evaluation is conducted under four scoring schemes, following the **SemEval / MUC** standard:

| Schema | Boundary Match | Type Match | Description |
|--------|---------------|------------|-------------|
| **Strict** | ✅ Exact | ✅ Required | Both the span boundaries and entity type must be exactly correct. This is the most rigorous scheme. |
| **Exact** | ✅ Exact | ❌ Ignored | Span boundaries must match exactly, but the entity type is not considered. |
| **Partial** | ⚠️ Overlap | ❌ Ignored | A predicted span that partially overlaps with the gold span receives partial credit. Useful for measuring boundary awareness. |
| **Entity Type** | ❌ Ignored | ✅ Required | Only checks whether the correct entity type was predicted, regardless of span boundaries. |

**Example:**

Given gold entity: `[Barack Obama]` of type `PER` at tokens 0–1

| Prediction | Strict | Exact | Partial | Entity Type |
|------------|:------:|:-----:|:-------:|:-----------:|
| `[Barack Obama]` → PER | ✅ | ✅ | ✅ | ✅ |
| `[Barack Obama]` → ORG | ❌ | ✅ | ✅ | ❌ |
| `[Barack]` → PER | ❌ | ❌ | ✅ | ✅ |
| `[Obama]` → PER | ❌ | ❌ | ✅ | ✅ |
| `[Barack]` → ORG | ❌ | ❌ | ✅ | ❌ |

> **Recommended primary metric:** Strict F1 for final model comparison; Partial F1 for diagnosing boundary errors.

---

## 🔧 Customization

- **Change the pre-trained BERT model**: Update the model name in the notebook (e.g., `vinai/phobert-base` for Vietnamese)
- **Add new entity types**: Update `entity2id.json` and `id2entity.json`, then retrain
- **Tune hyperparameters**: Adjust `learning_rate`, `num_epochs`, and `batch_size` in the notebook

---

## 📝 Notes

- The BERT model requires significant RAM/VRAM; a GPU is strongly recommended (Google Colab or local machine with CUDA).
- Input data must strictly follow the BIO format; verify the format carefully before replacing with a new dataset.
