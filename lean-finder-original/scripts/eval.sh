#!/bin/bash
# Encode queries and evaluate retrieval metrics (Recall@1/5/10, MRR).
# Run from the lean_retrieval/ root:  bash scripts/eval.sh

# ── paths to configure ────────────────────────────────────────────────────────
MODEL_NAME=delta-lab-ai/lean-finder
MODEL_REVISION=old-model
TEST_DIR=data/test                                # directory of .jsonl files; each file is one test set
                                                  # fields per line: query_id, query (or query_text), all_ids
CORPUS_EMBEDDING_DIR=data/corpus/corpus_embeddings
CORPUS_INDEX=data/corpus/search.index

OUTPUT_DIR=eval_results                           # per-test results go here

export HF_HOME=/path/to/your/hf_cache  # HuggingFace model cache
export PYTHONNOUSERSITE=1                         
# ──────────────────────────────────────────────────────────────────────────────

# Check corpus files; download the embeddings if missing
if [ ! -f "$CORPUS_EMBEDDING_DIR/corpus.0.pkl" ] || [ ! -f "$CORPUS_INDEX" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Corpus files not found — running download_corpus.py ..."
    python scripts/download_corpus.py
    if [ $? -ne 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: download_corpus.py failed. Aborting." >&2
        exit 1
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Download complete."
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Corpus files found, skipping download."
fi

for test_file in $TEST_DIR/*.jsonl; do
    [ -f "$test_file" ] || continue

    test_name=$(basename "$test_file" .jsonl)
    echo "========================================"
    echo "Processing: $test_name"

    QUERY_EMB_DIR=$OUTPUT_DIR/query_embeddings_$test_name
    RESULT_DIR=$OUTPUT_DIR/results_$test_name
    mkdir -p $QUERY_EMB_DIR $RESULT_DIR

    # Step 1: encode queries
    echo "Encoding queries..."
    CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
      --output_dir temp \
      --model_name_or_path $MODEL_NAME \
      --model_revision $MODEL_REVISION \
      --query_prefix "Given a query for a Lean 4 statement, retrieve the most relevant Lean 4 code. Query: " \
      --passage_prefix "" \
      --bf16 \
      --pooling eos \
      --append_eos_token \
      --normalize \
      --encode_is_query \
      --per_device_eval_batch_size 16 \
      --query_max_len 610 \
      --passage_max_len 210 \
      --dataset_name json \
      --dataset_path $test_file \
      --encode_output_path $QUERY_EMB_DIR/query.0.pkl 2>&1 | tee $QUERY_EMB_DIR/query.0.log

    # Step 2: retrieve and evaluate
    echo "Retrieving and evaluating..."
    CUDA_VISIBLE_DEVICES=0 python scripts/eval.py \
      --save_dir $RESULT_DIR \
      --query_emb_dir $QUERY_EMB_DIR \
      --corpus_emb_dir $CORPUS_EMBEDDING_DIR \
      --eval_file $test_file \
      --top_k 500 \
      --batch_size 32 2>&1 | tee $RESULT_DIR/retrieval.log

    echo "Results saved to $RESULT_DIR"
done

echo "All test files processed."
