import glob
import os
import random
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import (
    ChainDataset,
    ConcatDataset,
    DataLoader,
    Dataset,
    IterableDataset,
    get_worker_info,
)

def load_split_metadata(split_root: str) -> pd.DataFrame:
    """Finds all `metadata_*.parquet` under split_root and concatenates them."""
    pattern = os.path.join(split_root, "metadata_*.parquet")
    all_parquets = sorted(glob.glob(pattern))
    if not all_parquets:
        raise FileNotFoundError(f"No metadata_*.parquet found under {split_root}")

    dfs = []
    for pq_path in all_parquets:
        table = pq.read_table(pq_path)
        df = table.to_pandas()

        # Ensure required columns exist
        missing = {"sample_id", "states_file"} - set(df.columns)
        if missing:
            raise KeyError(f"Columns {missing} not found in {pq_path}")
        dfs.append(df)
    result = pd.concat(dfs, ignore_index=True)
    return result


def hidden_states_collate_fn(batch):
    """Pads hidden states per layer and batches them."""
    batch_size = len(batch)
    first_states = batch[0]["states"]
    num_layers = first_states.size(0)   
    hidden_size = first_states.size(2)  
    dtype = first_states.dtype

    seq_lens = [sample["states"].size(1) for sample in batch]  # shape [num_layers, seq_len], but size(1) same across layers
    max_seq = max(seq_lens)

    mask_batch = torch.zeros((batch_size, max_seq), dtype=torch.bool)
    for i, S in enumerate(seq_lens):
        mask_batch[i, :S] = True

    batched_states = torch.zeros((batch_size, num_layers, max_seq, hidden_size), dtype=dtype)
    for i, sample in enumerate(batch):
        s = sample["states"]  # [L, S_i, H]
        seq_len = s.size(1)
        batched_states[i, :, :seq_len, :] = s

    labels = torch.tensor([sample["labels"] for sample in batch], dtype=torch.float)

    return {
        "batched_states": batched_states,
        "mask": mask_batch,
        "labels": labels
    }

from torch.utils.data import IterableDataset, get_worker_info

class StatesIterableDataset(IterableDataset):
    """Iterable dataset for hidden states."""
    def __init__(
        self,
        metadata_df: pd.DataFrame,
        root_dir: str,
        buffer_size: int = 100,
        shuffle_shards: bool = True,
        label_cols: Optional[List[str]] = None,
        verbose: bool = False
    ):
        super().__init__()
        self.root_dir = root_dir
        self.buffer_size = buffer_size
        self.shuffle_shards = shuffle_shards

        all_columns = set(metadata_df.columns)
        reserved_cols = {"states_file", "sample_id"}
        if label_cols is None:
            self.label_cols = list(all_columns - reserved_cols)
        else:
            missing = set(label_cols) - all_columns
            if missing:
                raise KeyError(f"Missing label columns in metadata: {missing}")
            self.label_cols = label_cols

        self.metadata = metadata_df.reset_index(drop=True)
        self.total_samples = len(self.metadata)

        gb = self.metadata.groupby("states_file")  
        self.shard_files = list(gb.groups.keys())
        self.shard_to_indices = {k: list(v) for k, v in gb.indices.items()}  

        if verbose:
            print(
                f"[INFO] IterableDataset initialized with "
                f"{len(self.shard_files)} shards, {self.total_samples} samples, "
                f"label columns: {self.label_cols}"
            )

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        shard_files = self.shard_files.copy()

        worker = get_worker_info()
        if worker is None:
            rng = random
            if self.shuffle_shards:
                rng.shuffle(shard_files)
        else:
            base_seed = (torch.initial_seed() - worker.id) % (2**32)
            rng = random.Random(base_seed)

            if self.shuffle_shards:
                rng.shuffle(shard_files)

            shard_files = shard_files[worker.id :: worker.num_workers]

        buffer: list[dict] = []

        for shard_file in shard_files:
            full_path = os.path.join(self.root_dir, shard_file)
            shard_dict = torch.load(full_path, map_location="cpu", weights_only=False)

            idxs = self.shard_to_indices[shard_file]
            rows = self.metadata.iloc[idxs]

            for row in rows.itertuples(index=False):
                sample_id = int(getattr(row, "sample_id"))
                labels = [getattr(row, col) for col in self.label_cols]

                if sample_id not in shard_dict:
                    raise KeyError(
                        f"sample_id={sample_id} not found in shard {shard_file}. "
                        f"Check metadata vs shard contents."
                    )

                sample_data = shard_dict[sample_id]
                sample = {
                    "states": sample_data["states"],
                    "labels": labels,
                    "sample_id": sample_id,
                }

                if self.buffer_size > 0:
                    if len(buffer) < self.buffer_size:
                        buffer.append(sample)
                    else:
                        j = rng.randint(0, self.buffer_size - 1)
                        yield buffer[j]
                        buffer[j] = sample
                else:
                    yield sample

            del shard_dict

        if self.buffer_size > 0:
            rng.shuffle(buffer)
            for sample in buffer:
                yield sample

    def __len__(self):
        return self.total_samples

class StatesInMemoryDataset(Dataset):
    """Map-style dataset that loads every sample into RAM."""
    def __init__(
        self,
        metadata_df: pd.DataFrame,
        root_dir: str,
        label_cols: List[str],
        verbose: bool = False
    ):
        super().__init__()

        self.label_cols = label_cols

        self._samples: List[Dict[str, Any]] = []
        grouped = metadata_df.groupby("states_file")

        for shard_file, rows in grouped:
            shard_path = os.path.join(root_dir, shard_file)
            shard_dict = torch.load(shard_path, map_location="cpu", weights_only=False)

            for _, row in rows.iterrows():
                sid = int(row["sample_id"])
                sample_data = shard_dict[sid]        

                states = sample_data["states"]
                sample = {
                    "states": states,
                    "labels": [row[col] for col in self.label_cols],
                    "sample_id": sid,
                }
                self._samples.append(sample)

            del shard_dict   

        random.shuffle(self._samples)

        if verbose:
            print(f"[INFO] StatesInMemoryDataset loaded {len(self._samples):,} samples "
                  f"({len(grouped)} shards) into RAM.")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._samples[idx]

def load_states_data(
    dataset_dir: str,
    label_cols: Optional[List[str]] = None,
    merge_train_val: bool = False,
    batch_size: int = 64,
    buffer_size: int = 100,
    shuffle_shards_train: bool = True,
    num_workers: int = 0,
    dataset_type: str = "map",
    verbose: bool = True
):
    """
    General loader for datasets of hidden states + labels described in metadata Parquet files.
    """
    # Paths for splits
    root_dir_train = os.path.join(dataset_dir, "train")
    root_dir_val = os.path.join(dataset_dir, "validation")
    root_dir_test = os.path.join(dataset_dir, "test")

    # Load metadata DataFrames
    train_meta_df = load_split_metadata(root_dir_train)
    val_meta_df = load_split_metadata(root_dir_val)
    test_meta_df = load_split_metadata(root_dir_test)

    # Dataset type check
    if dataset_type == "map":
        dataset_class = StatesInMemoryDataset
    elif dataset_type == "iterable":
        dataset_class = StatesIterableDataset
    else:
        raise ValueError(
            "dataset_type must be either 'map' or 'iterable'"
        )
    
    # Label Columns check
    if label_cols is None or len(label_cols) == 0:
        raise ValueError(
            "label_cols must be provided explicitly."
        )
    
    # Dataset creator function
    def make_dataset(meta_df, root_dir, buffer_size, shuffle_shards):
        if meta_df is None:
            return None

        if dataset_type == "map":
            return StatesInMemoryDataset(
                metadata_df=meta_df,
                root_dir=root_dir,
                label_cols=label_cols,
                verbose=verbose
            )
        else:  # "iterable"
            return StatesIterableDataset(
                metadata_df=meta_df,
                root_dir=root_dir,
                buffer_size=buffer_size,
                shuffle_shards=shuffle_shards,
                label_cols=label_cols,
                verbose=verbose
            )

    # Training dataset
    train_ds = make_dataset(
        meta_df         = train_meta_df,
        root_dir        = root_dir_train,
        buffer_size     = buffer_size,
        shuffle_shards  = shuffle_shards_train,
    )
    
    # Validation dataset
    val_ds = make_dataset(
        meta_df         = val_meta_df,
        root_dir        = root_dir_val,
        buffer_size     = 0,
        shuffle_shards  = False, 
    )
    
    # Test dataset
    test_ds = make_dataset(
        meta_df         = test_meta_df, 
        root_dir        = root_dir_test, 
        buffer_size     = 0, 
        shuffle_shards  = False, 
    )

    assert train_ds is not None, "train_ds is None"
    assert val_ds is not None, "val_ds is None"
    assert test_ds is not None, "test_ds is None"

    # If we are not doing hyperparam search, we merge train and val so as to train on the whole dataset 
    if merge_train_val:
        if dataset_type == 'iterable':
            train_ds = ChainDataset([train_ds, val_ds])
        else:
            train_ds = ConcatDataset([train_ds, val_ds])
        val_ds = None 
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle = ( dataset_type == 'map' ),  # The iterable Dataset handles shuffling internally
        collate_fn=hidden_states_collate_fn,
        num_workers=num_workers
    ) if train_ds is not None else None

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=hidden_states_collate_fn,
        num_workers=num_workers
    ) if val_ds is not None else None

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=hidden_states_collate_fn,
        num_workers=num_workers
    ) if test_ds is not None else None

    if verbose:
        if train_loader is not None:
            try: print(f"[INFO] Train loader batches: {len(train_loader)}")
            except: pass
        if val_loader is not None:
            try: print(f"[INFO] Val loader batches: {len(val_loader)}")
            except: pass
        if test_loader is not None:
            try: print(f"[INFO] Test loader batches: {len(test_loader)}")
            except: pass
        print(f"[INFO] Using label columns: {label_cols}")

    return train_loader, val_loader, test_loader, label_cols
