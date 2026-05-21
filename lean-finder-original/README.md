# Lean Finder (Original)

Code for the paper **"Lean Finder: Semantic Search For Mathlib That Understands User Intents"** ([arXiv:2510.15940](https://arxiv.org/pdf/2510.15940)).

> **Looking for the best model?**
> This folder is here only for **reproducibility** of the paper results. An improved version of Lean Finder — better optimized for Mathlib search and significantly more accurate — is the default in this repository. See the [parent README](../README.md) for the self-hosting and usage instructions for the updated model. For practical use, we recommend the updated model and do **not** recommend the original one in this folder.

---

## Overview

This codebase encodes Mathlib lemmas and queries into dense embeddings using a fine-tuned language model, builds a FAISS index over the corpus, and retrieves the top-k most relevant lemmas for a given query. Evaluation reports Recall@1/5/10 and MRR.

- **Model**: [`delta-lab-ai/lean-finder`](https://huggingface.co/delta-lab-ai/lean-finder) (revision `old-model`)
- **Corpus**: 244,521 Mathlib lemmas (`data/corpus/full_info_corpus.jsonl`)
- **Test sets**: 5 query types, described below

---

## Requirements

Python 3.10+ and a GPU with at least 16GB of VRAM are required.

```bash
pip install -r requirements.txt
```

---

## Reproducing Paper Results

Run evaluation on all five test sets with one command. **Run from the repository root.**

```bash
bash scripts/eval.sh
```

The script will:
1. Auto-download pre-built corpus embeddings, the FAISS index, and the corpus JSONL (`full_info_corpus.jsonl`) from Hugging Face if they are not already present under `data/corpus/`.
2. Encode each test set's queries with the model.
3. Retrieve the top-500 candidates per query.
4. Compute Recall@1, Recall@5, Recall@10, and MRR.

Results are written to `eval_results/results_<test_name>/evaluation_results.json`.

### Configuration

Edit the variables at the top of `scripts/eval.sh` before running:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `delta-lab-ai/lean-finder` | HF model repo |
| `MODEL_REVISION` | `old-model` | Model revision (branch/tag) |
| `TEST_DIR` | `data/test` | Directory of `.jsonl` test files |
| `CORPUS_EMBEDDING_DIR` | `data/corpus/corpus_embeddings` | Pre-built corpus embeddings |
| `CORPUS_INDEX` | `data/corpus/search.index` | Pre-built FAISS index |
| `OUTPUT_DIR` | `eval_results` | Where results are written |
| `HF_HOME` | *(set this)* | Local HuggingFace cache directory |

### Test Sets

| File | Queries | Query type |
|---|---|---|
| `raw_proof_state.jsonl` | 2,224 | Raw Lean 4 proof state |
| `augmented_proof_state.jsonl` | 2,224 | Proof state augmented with intent |
| `augmented_statement.jsonl` | 1,000 | Formal statement with hint |
| `informalized_statement.jsonl` | 1,000 | Natural-language statement |
| `synthetic_user_query.jsonl` | 1,000 | Free-form natural-language question |

Each `.jsonl` file has one JSON object per line with the following fields:

```json
{
  "query_id": 123,
  "query": "<query text>",
  "positive_passages": [{"docid": 456, "text": "..."}],
  "negative_passages": [...]
}
```

---

## Building a New Index

> **You usually don't need this.** `scripts/download_corpus.py` already downloads the **entire prebuilt corpus** from Hugging Face — the corpus JSONL (`full_info_corpus.jsonl`), the corpus embeddings (`corpus.*.pkl`), and the FAISS index (`search.index`). If you just want to reproduce the paper results or search over the default 244k Mathlib lemmas, run `download_corpus.py` and skip this section.
>
> Use `scripts/construct_index.sh` **only** when you want to build an index over a **custom dataset** (your own JSONL corpus).

```bash
# Default corpus (prebuilt — JSONL + embeddings + FAISS index):
python scripts/download_corpus.py

# Custom corpus (encode your own JSONL and build a fresh index):
bash scripts/construct_index.sh
```

### What `construct_index.sh` does

1. **Encodes** every passage in the corpus JSONL file into dense embeddings using the model, saving them to `output/corpus_embeddings/corpus.0.pkl`.
2. **Builds** a FAISS `IndexFlatIP` (exact inner-product search) from those embeddings, writing it to `output/search.index`.

### Configuration

Edit the variables at the top of `scripts/construct_index.sh`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `delta-lab-ai/lean-finder` | HF model repo |
| `MODEL_REVISION` | `old-model` | Model revision (branch/tag) |
| `CORPUS_PATH` | `data/corpus/full_info_corpus.jsonl` | Corpus to encode |
| `OUTPUT_DIR` | `output` | Root output directory |
| `HF_HOME` | *(set this)* | Local HuggingFace cache directory |

### Corpus Format

Each line of the corpus JSONL must be a JSON object with at minimum:

```json
{
  "docid": 0,
  "text": "<passage text>"
}
```

Optional fields (`title`, `formal_name`, `path`, etc.) are ignored during encoding but may be kept for reference.

---

## Project Structure

```
lean-finder-original/
├── data/
│   ├── corpus/
│   │   └── full_info_corpus.jsonl      # 244k Mathlib lemmas
│   └── test/                           # 5 query-type test sets
├── scripts/
│   ├── download_corpus.py              # Downloads full prebuilt corpus (JSONL + embeddings + FAISS index) from HF
│   ├── construct_index.py              # Builds FAISS index from embeddings (for custom datasets)
│   ├── construct_index.sh              # End-to-end: encode custom corpus + build index
│   └── eval.sh                         # End-to-end: encode queries + evaluate
├── tevatron/retriever/
│   ├── arguments.py                    # Dataclass argument definitions
│   ├── collator.py                     # Tokenization/padding collator
│   ├── dataset.py                      # HF dataset wrapper for encoding
│   ├── searcher.py                     # FAISS search wrapper
│   ├── modeling/
│   │   ├── encoder.py                  # Base encoder model (with LoRA support)
│   │   └── dense.py                    # Dense retrieval model + pooling
│   └── driver/
│       ├── encode.py                   # Encoding entrypoint (run as module)
│       └── search.py                   # Search entrypoint (run as module)
└── requirements.txt
```

