#!/bin/bash
# Build corpus embeddings and FAISS index.
# Run from the lean_retrieval/ root:  bash scripts/construct_index.sh

# ── paths to configure ────────────────────────────────────────────────────────
MODEL_NAME=delta-lab-ai/lean-finder
MODEL_REVISION=old-model
CORPUS_PATH=data/corpus/full_info_corpus.jsonl

OUTPUT_DIR=output                                 # all outputs go here
CORPUS_EMBEDDING_DIR=$OUTPUT_DIR/corpus_embeddings
INDEX_PATH=$OUTPUT_DIR/search.index

export HF_HOME=/path/to/your/hf_cache              # HuggingFace model cache
export PYTHONNOUSERSITE=1                         # use only conda env packages, ignore user-level pip installs
# ──────────────────────────────────────────────────────────────────────────────

mkdir -p $CORPUS_EMBEDDING_DIR

echo "Step 1: Encoding corpus..."
CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
  --output_dir temp \
  --model_name_or_path $MODEL_NAME \
  --model_revision $MODEL_REVISION \
  --query_prefix "" \
  --passage_prefix "" \
  --bf16 \
  --pooling eos \
  --append_eos_token \
  --normalize \
  --per_device_eval_batch_size 64 \
  --query_max_len 610 \
  --passage_max_len 210 \
  --dataset_name json \
  --dataset_path $CORPUS_PATH \
  --encode_output_path $CORPUS_EMBEDDING_DIR/corpus.0.pkl 2>&1 | tee $CORPUS_EMBEDDING_DIR/corpus.log

echo "Step 2: Building FAISS index..."
python scripts/construct_index.py \
  --corpus_embeddings_path $CORPUS_EMBEDDING_DIR/corpus.0.pkl \
  --index_output_path $INDEX_PATH

echo "Done. Index saved to $INDEX_PATH"
