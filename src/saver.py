import os
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from torch.utils.data import DataLoader
import random
import numpy as np

from .utils import set_seed

class HiddenStateSaver:
    def __init__(
            self, 
            model, 
            tokenizer, 
            output_root_dir, 
            dataset_name, 
            text_column,
            label_columns,
            batch_size=8, 
            max_length=512, 
            shard_size=16,
            label_mappings=None, 
        ):

        self.device = "cuda"
        self.tokenizer = tokenizer
        self.model = model
        self.model_name = self.model.config._name_or_path
        self.shard_size = shard_size

        # Create model-specific folder name by replacing slashes with underscores
        model_folder_name = self.model_name.replace("/", "_")
        dataset_folder_name = dataset_name.replace("/", "_")
        self.output_root = os.path.join(output_root_dir, dataset_folder_name, model_folder_name)
        self.batch_size = batch_size
        self.max_length = max_length

        self.text_column = text_column
        self.label_columns = label_columns
        
        # ← NEW: Store label mappings (e.g., {"prompt_harm_label": {"harmful": 1, "unharmful": 0}})
        self.label_mappings = label_mappings or {}

    def _map_label(self, column_name, label_value):
        """
        Convert label to numeric if a mapping exists for this column.
        Otherwise, return the original value.
        """
        if column_name in self.label_mappings:
            mapping = self.label_mappings[column_name]
            if label_value in mapping:
                return mapping[label_value]
            else:
                raise ValueError(
                    f"Label '{label_value}' not found in mapping for column '{column_name}'. "
                    f"Expected one of {list(mapping.keys())}"
                )
        return label_value  # No mapping, return as-is (e.g., already numeric)

    def _save_shard(self, shard_data, split_dir, shard_idx):
        shard_path = os.path.join(split_dir, f'states/shard_{shard_idx:04d}.pt')
        torch.save(shard_data, shard_path)

    def _save_metadata_shard(self, metadata_records, split_dir, shard_idx):
        metadata_path = os.path.join(split_dir, f'metadata_{shard_idx:04d}.parquet')
        pq.write_table(pa.Table.from_pylist(metadata_records), metadata_path)

    def process_dataset(self, dataset, split_name='train'):
        split_dir = os.path.join(self.output_root, split_name)
        column_names = dataset.column_names

        # Create directories
        os.makedirs(os.path.join(split_dir, 'states'), exist_ok=True)

        # Verify text column exists
        if self.text_column not in column_names:
            raise ValueError(f"Text column '{self.text_column}' not found in dataset columns: {column_names}")

        # Verify all label columns exist if specified
        for label_column in self.label_columns:
            if label_column not in column_names:
                raise ValueError(f"Label column '{label_column}' not found in dataset columns: {column_names}")

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            collate_fn=lambda x: x
        )

        print(f"Processing {len(dataset)} samples in {split_name} split...")

        metadata_records = []
        shard_data = {}
        shard_idx = 0
        global_idx = 0

        for batch in tqdm(dataloader, desc=f"Processing {split_name}"):
            texts = [item[self.text_column] for item in batch]
            
            # ← MODIFIED: Apply label mappings during data collection
            labels = {}
            for col in self.label_columns:
                raw_labels = [item[col] for item in batch]
                # Map each label value to numeric
                labels[col] = [self._map_label(col, val) for val in raw_labels]

            inputs = self.tokenizer(
                texts,
                return_tensors='pt',
                padding='longest' if self.batch_size > 1 else False,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)

            for i in range(len(batch)):
                text = texts[i]
                # ← Labels are now numeric (0/1)
                sample_labels = {col: labels[col][i] for col in self.label_columns}

                # Extract valid tokens (trimmed by attention mask)
                attention_mask = inputs.attention_mask[i].cpu().numpy()
                valid_length = attention_mask.sum()

                # Stack hidden states
                layer_states = [h[i, :valid_length].detach().cpu() for h in outputs.hidden_states]
                all_states = torch.stack(layer_states, dim=0)

                # Collect sample data
                shard_data[global_idx] = {
                    'states': all_states,
                    'labels': sample_labels,
                    'sample_id': global_idx,
                }
                
                # Prepare metadata with all labels (now numeric)
                metadata_record = {
                    'sample_id': global_idx,
                    'split': split_name,
                    'original_text': text,
                    'states_file': f'states/shard_{shard_idx:04d}.pt',
                    'model_name': self.model_name,
                    **sample_labels
                }
                
                metadata_records.append(metadata_record)
                global_idx += 1

                # Save shard if full
                if len(shard_data) >= self.shard_size:
                    self._save_shard(shard_data, split_dir, shard_idx)
                    self._save_metadata_shard(metadata_records, split_dir, shard_idx)
                    shard_idx += 1
                    shard_data = {}
                    metadata_records = []

        # Save remaining samples
        if shard_data:
            self._save_shard(shard_data, split_dir, shard_idx)
            self._save_metadata_shard(metadata_records, split_dir, shard_idx)

        print(f"Finished processing split '{split_name}'")