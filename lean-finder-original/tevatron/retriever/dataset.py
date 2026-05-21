import os
import logging
from datasets import load_dataset
from torch.utils.data import Dataset

from tevatron.retriever.arguments import DataArguments

logger = logging.getLogger(__name__)


class EncodeDataset(Dataset):
    """
    Dataset for encoding. Loads data and optionally shards it for distributed processing.
    """

    def __init__(self, data_args: DataArguments):
        self.data_args = data_args
        self.encode_data = load_dataset(
            self.data_args.dataset_name,
            self.data_args.dataset_config,
            data_files=self.data_args.dataset_path,
            split=self.data_args.dataset_split,
            cache_dir=self.data_args.dataset_cache_dir,
            num_proc=self.data_args.num_proc,
            trust_remote_code=True,
        )
        if self.data_args.dataset_number_of_shards > 1:
            self.encode_data = self.encode_data.shard(
                num_shards=self.data_args.dataset_number_of_shards,
                index=self.data_args.dataset_shard_index,
            )

    def __len__(self):
        return len(self.encode_data)

    def __getitem__(self, item):
        content = self.encode_data[item]
        if self.data_args.encode_is_query:
            content_id = content['query_id']
            content_text = content.get('query_text', content.get('query', ''))
            content_text = self.data_args.query_prefix + content_text
        else:
            content_id = content['docid']
            content_text = content.get('text', '')
            if 'title' in content:
                content_text = content['title'] + ' ' + content_text
            content_text = self.data_args.passage_prefix + content_text.strip()

        return content_id, content_text, None, None, None
