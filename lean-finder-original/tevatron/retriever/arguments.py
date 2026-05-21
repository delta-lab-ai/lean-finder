import os
import torch
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    model_revision: Optional[str] = field(
        default=None, metadata={"help": "Specific model version to use (branch, tag, or commit id)"}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Where do you want to store the pretrained models downloaded from s3"}
    )
    pooling: str = field(
        default='cls',
        metadata={"help": "pooling method: cls, mean, or eos"}
    )
    normalize: bool = field(
        default=False,
        metadata={"help": "normalize query and passage representations"}
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "temperature for softmax"}
    )
    lora: bool = field(default=False,
        metadata={"help": "load model with LoRA adapter"}
    )
    lora_name_or_path: Optional[str] = field(
        default=None, metadata={"help": "Path to LoRA adapter weights"}
    )
    lora_r: int = field(default=16, metadata={"help": "lora r"})
    lora_alpha: int = field(default=64, metadata={"help": "lora alpha"})
    lora_dropout: float = field(default=0.1, metadata={"help": "lora dropout"})
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj",
        metadata={"help": "comma-separated lora target modules"}
    )
    attn_implementation: Optional[str] = field(
        default="flash_attention_2",
        metadata={"help": "attention implementation: eager, sdpa, or flash_attention_2"}
    )


@dataclass
class DataArguments:
    dataset_name: str = field(
        default='json', metadata={"help": "huggingface dataset name"}
    )
    dataset_config: str = field(
        default=None, metadata={"help": "huggingface dataset config"}
    )
    dataset_path: str = field(
        default=None, metadata={"help": "Path to local data files or directory"}
    )
    dataset_split: str = field(
        default='train', metadata={"help": "dataset split"}
    )
    dataset_cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Cache directory for huggingface datasets"}
    )
    dataset_number_of_shards: int = field(
        default=1, metadata={"help": "number of shards to split the dataset into"}
    )
    dataset_shard_index: int = field(
        default=0, metadata={"help": "shard index, used with dataset_number_of_shards"}
    )
    encode_is_query: bool = field(default=False)
    encode_output_path: str = field(default=None, metadata={"help": "where to save the embeddings"})
    query_max_len: Optional[int] = field(
        default=32,
        metadata={"help": "Max token length for queries"}
    )
    passage_max_len: Optional[int] = field(
        default=128,
        metadata={"help": "Max token length for passages"}
    )
    query_prefix: str = field(default='', metadata={"help": "prefix prepended to each query"})
    passage_prefix: str = field(default='', metadata={"help": "prefix prepended to each passage"})
    append_eos_token: bool = field(
        default=False, metadata={"help": "append eos token to query and passage"}
    )
    pad_to_multiple_of: Optional[int] = field(
        default=16,
        metadata={"help": "Pad sequences to a multiple of this value (enables Tensor Core usage)"}
    )
    num_proc: int = field(
        default=1, metadata={"help": "number of processes for loading the dataset"}
    )
    padding_side: str = field(
        default='right',
        metadata={"help": "tokenizer padding side: left or right"}
    )


@dataclass
class TevatronTrainingArguments:
    """Minimal inference-only argument class. No transformers.TrainingArguments dependency."""
    output_dir: str = field(default="output", metadata={"help": "Unused; kept so existing CLI calls with --output_dir still parse"})
    per_device_eval_batch_size: int = field(default=8, metadata={"help": "Batch size per GPU for encoding"})
    dataloader_num_workers: int = field(default=0, metadata={"help": "Number of dataloader worker processes"})
    fp16: bool = field(default=False, metadata={"help": "Use float16 precision"})
    bf16: bool = field(default=False, metadata={"help": "Use bfloat16 precision"})

    @property
    def local_rank(self) -> int:
        return int(os.environ.get("LOCAL_RANK", -1))

    @property
    def n_gpu(self) -> int:
        return torch.cuda.device_count() if torch.cuda.is_available() else 0

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
