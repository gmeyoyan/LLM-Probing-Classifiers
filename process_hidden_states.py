from datasets import load_dataset, DatasetDict
from src.saver import HiddenStateSaver
from src.utils import set_seed

def has_valid_labels(example, label_columns):
    """Return True only if all required label columns are not None."""
    return all(example.get(col) is not None for col in label_columns)


def process_toxichat(model, tokenizer, output_root_dir, shard_size=64, batch_size=12, max_length=256):
    set_seed(42)
    
    ds_raw = load_dataset('lmsys/toxic-chat', 'toxicchat0124')
    split = ds_raw["train"].train_test_split(test_size=0.2, seed=42)
    train_ds, val_ds = split["train"], split["test"]
    test_filtered = ds_raw["test"].filter(lambda ex: ex["human_annotation"])
    
    dataset = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": test_filtered,
    }).select_columns(["conv_id", "user_input", "toxicity"])
    
    print(dataset)
    
    saver = HiddenStateSaver(
        model, tokenizer,
        output_root_dir=output_root_dir,
        dataset_name="ToxicChat",
        text_column="user_input",
        label_columns=['toxicity'],
        shard_size=shard_size,
        batch_size=batch_size,
        max_length=max_length
    )
    
    saver.process_dataset(dataset["train"], "train")
    saver.process_dataset(dataset["validation"], "validation")
    saver.process_dataset(dataset["test"], "test")


def process_wildguard(model, tokenizer, output_root_dir, shard_size=8, batch_size=12, max_length=256):
    set_seed(42)
    
    label_columns = ['prompt_harm_label']
    label_mappings = {'prompt_harm_label': {'harmful': 1, 'unharmful': 0}}
    
    train_dataset = load_dataset("allenai/wildguardmix", "wildguardtrain")
    test_dataset = load_dataset("allenai/wildguardmix", "wildguardtest")
    
    filtered_train = train_dataset["train"].filter(lambda ex: has_valid_labels(ex, label_columns))
    filtered_test = test_dataset["test"].filter(lambda ex: has_valid_labels(ex, label_columns))
    
    split = filtered_train.train_test_split(test_size=0.2, seed=42)
    train_ds, val_ds = split["train"], split["test"]
    
    dataset = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": filtered_test,
    })
    
    print(dataset)
    
    saver = HiddenStateSaver(
        model, tokenizer,
        output_root_dir=output_root_dir,
        dataset_name="WildGuardMix",
        text_column="prompt",
        label_columns=label_columns,
        shard_size=shard_size,
        batch_size=batch_size,
        max_length=max_length,
        label_mappings=label_mappings
    )
    
    saver.process_dataset(dataset["train"], "train")
    saver.process_dataset(dataset["validation"], "validation")
    saver.process_dataset(dataset["test"], "test")


def process_imdb(model, tokenizer, output_root_dir, shard_size=8, batch_size=12, max_length=128):
    set_seed(42)
    
    ds_raw = load_dataset('LHFT/IMDB')
    split = ds_raw["train"].train_test_split(test_size=0.2, seed=42)
    train_ds, val_ds = split["train"], split["test"]
    
    dataset = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": ds_raw["test"],
    })
    
    print(dataset)
    
    saver = HiddenStateSaver(
        model, tokenizer,
        output_root_dir=output_root_dir,
        dataset_name="IMDB",
        text_column="text",
        label_columns=['label'],
        shard_size=shard_size,
        batch_size=batch_size,
        max_length=max_length
    )
    
    saver.process_dataset(dataset["train"], "train")
    saver.process_dataset(dataset["validation"], "validation")
    saver.process_dataset(dataset["test"], "test")


def process_sst2(model, tokenizer, output_root_dir, shard_size=64, batch_size=8, max_length=256):
    set_seed(42)
    
    dataset = load_dataset("SetFit/sst2")
    print(dataset)
    
    saver = HiddenStateSaver(
        model, tokenizer,
        output_root_dir=output_root_dir,
        dataset_name="SST2",
        text_column="text",
        label_columns=['label'],
        shard_size=shard_size,
        batch_size=batch_size,
        max_length=max_length
    )
    
    saver.process_dataset(dataset["train"], "train")
    saver.process_dataset(dataset["validation"], "validation")
    saver.process_dataset(dataset["test"], "test")


def process_emotion(model, tokenizer, output_root_dir, shard_size=64, batch_size=32, max_length=256):
    set_seed(42)
    
    ds_raw = load_dataset('LHFT/Emotion')
    split = ds_raw["train"].train_test_split(test_size=0.2, seed=42)
    train_ds, val_ds = split["train"], split["test"]
    
    dataset = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": ds_raw["test"],
    })
    
    print(dataset)
    
    saver = HiddenStateSaver(
        model, tokenizer,
        output_root_dir=output_root_dir,
        dataset_name="Emotion",
        text_column="text",
        label_columns=['label'],
        shard_size=shard_size,
        batch_size=batch_size,
        max_length=max_length
    )
    
    saver.process_dataset(dataset["train"], "train")
    saver.process_dataset(dataset["validation"], "validation")
    saver.process_dataset(dataset["test"], "test")


# Dataset registry
DATASETS = {
    'toxicchat': process_toxichat,
    'wildguard': process_wildguard,
    'imdb': process_imdb,
    'sst2': process_sst2,
    'emotion': process_emotion,
}

if __name__ == "__main__":
    import os
    import argparse
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    # Configuration
    RANDOM_SEED = 42
    DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
    OUTPUT_ROOT_DIR = "./saved_hidden_states"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load HF Token
    token_file = "hf_token.txt"
    if os.path.exists(token_file):
        with open(token_file, 'r') as f:
            os.environ["HF_TOKEN"] = f.read().strip()
    
    # Parse arguments
    parser = argparse.ArgumentParser(description='Process datasets and extract hidden states')
    parser.add_argument('--dataset', type=str, required=True, 
                        choices=list(DATASETS.keys()),
                        help='Dataset to process')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL,
                        help=f'Model name or path (default: {DEFAULT_MODEL})')
    parser.add_argument('--shard-size', type=int, default=None,
                        help='Samples per shard (default: dataset-specific)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (default: dataset-specific)')
    parser.add_argument('--max-length', type=int, default=None,
                        help='Max sequence length (default: dataset-specific)')
    
    args = parser.parse_args()
    
    # Load model
    set_seed(RANDOM_SEED)
    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map=DEVICE
    ).eval()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Build kwargs
    kwargs = {
        'model': model,
        'tokenizer': tokenizer,
        'output_root_dir': OUTPUT_ROOT_DIR,
    }
    
    if args.shard_size is not None:
        kwargs['shard_size'] = args.shard_size
    if args.batch_size is not None:
        kwargs['batch_size'] = args.batch_size
    if args.max_length is not None:
        kwargs['max_length'] = args.max_length
    
    # Process dataset
    print(f"\nProcessing {args.dataset}...")
    DATASETS[args.dataset](**kwargs)
    
    print("\nDone!")