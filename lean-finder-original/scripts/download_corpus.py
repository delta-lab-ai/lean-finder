"""Download corpus embeddings and search index from the HF model repo."""

import os
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "delta-lab-ai/lean-finder"
REPO_TYPE = "model"
REVISION = "old-model"

CORPUS_EMB_DIR = "data/corpus/corpus_embeddings"
CORPUS_DIR = "data/corpus"

os.makedirs(CORPUS_EMB_DIR, exist_ok=True)
os.makedirs(CORPUS_DIR, exist_ok=True)

api = HfApi()

# Discover all corpus.*.pkl files in the repo at this revision
all_files = api.list_repo_files(repo_id=REPO_ID, repo_type=REPO_TYPE, revision=REVISION)
pkl_files = [f for f in all_files if f.startswith("corpus.") and f.endswith(".pkl")]
print(f"Found {len(pkl_files)} corpus pkl file(s): {pkl_files}")

for repo_path in pkl_files:
    local_path = os.path.join(CORPUS_EMB_DIR, os.path.basename(repo_path))
    print(f"Downloading {repo_path} -> {local_path} ...", flush=True)
    hf_hub_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        revision=REVISION,
        filename=repo_path,
        local_dir=CORPUS_EMB_DIR,
    )
    # hf_hub_download may nest by filename; move to flat destination if needed
    nested = os.path.join(CORPUS_EMB_DIR, repo_path)
    if os.path.exists(nested) and nested != local_path:
        os.rename(nested, local_path)
    print(f"  Saved to {local_path}", flush=True)

# Download search.index
print(f"Downloading search.index -> {CORPUS_DIR}/search.index ...", flush=True)
hf_hub_download(
    repo_id=REPO_ID,
    repo_type=REPO_TYPE,
    revision=REVISION,
    filename="search.index",
    local_dir=CORPUS_DIR,
)
nested_index = os.path.join(CORPUS_DIR, "search.index")
print(f"  Saved to {nested_index}", flush=True)

# Download full_info_corpus.jsonl
print(f"Downloading full_info_corpus.jsonl -> {CORPUS_DIR}/full_info_corpus.jsonl ...", flush=True)
hf_hub_download(
    repo_id=REPO_ID,
    repo_type=REPO_TYPE,
    revision=REVISION,
    filename="full_info_corpus.jsonl",
    local_dir=CORPUS_DIR,
)
print(f"  Saved to {CORPUS_DIR}/full_info_corpus.jsonl", flush=True)

print("All downloads complete.")
