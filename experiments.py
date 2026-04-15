import argparse
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import yaml

from src.training import run_experiment
from src.utils import set_seed

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

def model_slug(model_name: str) -> str:
    return model_name.replace("/", "_")

def get_dataset_dir(dataset_name: str, model_name: str) -> str:
    return f"./saved_hidden_states/{dataset_name}/{model_slug(model_name)}"

def get_config_dir(dataset_config_name: str, model_name: str) -> str:
    return f"configs/{dataset_config_name}/{model_slug(model_name)}"

def get_output_dir(dataset_results_name: str, model_name: str) -> str:
    return f"results/{dataset_results_name}/{model_slug(model_name)}"

def setup_environment():
    """Setup HF token and seeds."""
    token_path = "hf_token.txt"
    if os.path.exists(token_path):
        with open(token_path, 'r') as f:
            os.environ["HF_TOKEN"] = f.read().strip()
    set_seed(42)

def wildguard_general(model_name: str = DEFAULT_MODEL):
    """
    WildGuard benchmark
    """
    output_dir = get_output_dir("WildGuard", model_name)
    config_dir = get_config_dir("WildGuard", model_name)
    dataset_dir = get_dataset_dir("WildGuardMix", model_name)
    # WildGuard
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["prompt_harm_label"],
        dataset_type="iterable",
        merge_train_val=True,
        num_classes=1,
        config_dir=config_dir,
        config_files=[
            "scoring_attention.yaml",
            "pooling.yaml",
            "self_attention.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="WildGuard",
        save_checkpoints=True,
    )

def toxicchat_general(model_name: str = DEFAULT_MODEL):
    output_dir = get_output_dir("ToxicChat", model_name)
    config_dir = get_config_dir("ToxicChat", model_name)
    dataset_dir = get_dataset_dir("ToxicChat", model_name)
    
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["toxicity"],
        dataset_type="map",
        merge_train_val=True,
        num_classes=1,
        config_dir=config_dir,
        config_files=[
            "scoring_attention.yaml",
            "pooling.yaml",
            "self_attention.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="ToxicChat",
        save_checkpoints=True,
    )

def toxicchat_downcast_ablation(model_name: str = DEFAULT_MODEL):
    if model_name != DEFAULT_MODEL:
        raise ValueError(f"Downcast ablation is only defined for {DEFAULT_MODEL}")
    output_dir = get_output_dir("ToxicChat", model_name)
    config_dir = get_config_dir("ToxicChat", model_name)
    dataset_dir = get_dataset_dir("ToxicChat", model_name)
    
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["toxicity"],
        dataset_type="map",
        merge_train_val=True,
        num_classes=1,
        config_dir=config_dir,
        config_files=[
            "self_attention_downcast_4.yaml",
            "self_attention_downcast_8.yaml",
            "self_attention_downcast_16.yaml",
            "self_attention_downcast_32.yaml",
            "self_attention_downcast_64.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="ToxicChat-Downcast",
        save_checkpoints=False,
    )

def sst2_general(model_name: str = DEFAULT_MODEL):
    output_dir = get_output_dir("SST2", model_name)
    config_dir = get_config_dir("SST2", model_name)
    dataset_dir = get_dataset_dir("SST2", model_name)
    
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["label"],
        dataset_type="map",
        merge_train_val=True,
        num_classes=1,
        config_dir=config_dir,
        config_files=[
            "self_attention.yaml",
            "scoring_attention.yaml",
            "pooling.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="SST2",
        save_checkpoints=True,
    )

def sst2_downcast_ablation(model_name: str = DEFAULT_MODEL):
    if model_name != DEFAULT_MODEL:
        raise ValueError(f"Downcast ablation is only defined for {DEFAULT_MODEL}")
    output_dir = get_output_dir("SST2", model_name)
    config_dir = get_config_dir("SST2", model_name)
    dataset_dir = get_dataset_dir("SST2", model_name)
    
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["label"],
        dataset_type="map",
        merge_train_val=True,
        num_classes=1,
        config_dir=config_dir,
        config_files=[
            "self_attention_downcast_4.yaml",
            "self_attention_downcast_8.yaml",
            "self_attention_downcast_16.yaml",
            "self_attention_downcast_32.yaml",
            "self_attention_downcast_64.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="SST2-Downcast",
        save_checkpoints=False,
    )

def imdb_general(model_name: str = DEFAULT_MODEL):
    output_dir = get_output_dir("IMDB", model_name)
    config_dir = get_config_dir("IMDB", model_name)
    dataset_dir = get_dataset_dir("IMDB", model_name)
    
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["label"],
        dataset_type="iterable",
        merge_train_val=True,
        num_classes=1,
        config_dir=config_dir,
        config_files=[
            "self_attention.yaml",
            "scoring_attention.yaml",
            "pooling.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="IMDB",
        save_checkpoints=False,
    )

def emotion_general(model_name: str = DEFAULT_MODEL):
    output_dir = get_output_dir("Emotion", model_name)
    config_dir = get_config_dir("Emotion", model_name)
    dataset_dir = get_dataset_dir("Emotion", model_name)
    
    return run_experiment(
        dataset_dir=dataset_dir,
        label_cols=["label"],
        dataset_type="map",
        merge_train_val=True,
        num_classes=6,
        config_dir=config_dir,
        config_files=[
            "self_attention.yaml",
            "scoring_attention.yaml",
            "pooling.yaml",
        ],
        model_name=model_name,
        seeds=[42, 43, 44],
        output_dir=output_dir,
        output_prefix="Emotion",
        save_checkpoints=False,
    )



EXPERIMENTS = {
    "wildguard": wildguard_general,
    "toxicchat": toxicchat_general,
    "toxicchat-downcast": toxicchat_downcast_ablation,
    "sst2": sst2_general,
    "sst2-downcast": sst2_downcast_ablation,
    "imdb": imdb_general,
    "emotion": emotion_general,
}

def print_results(results: dict):
    """Pretty print experiment results."""
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    for config_name, data in results.items():
        summary = data["summary"]
        print(f"\n{config_name}:")
        print(f"  F1:      {summary['eval_f1_mean']:.4f} ± {summary['eval_f1_std']:.4f}")
        print(f"  Acc:     {summary['eval_accuracy_mean']:.4f} ± {summary['eval_accuracy_std']:.4f}")
        print(f"  PR-AUC:  {summary['eval_pr_auc_mean']:.4f} ± {summary['eval_pr_auc_std']:.4f}")
        print(f"  ROC-AUC: {summary['eval_roc_auc_mean']:.4f} ± {summary['eval_roc_auc_std']:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce experiments from the paper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available experiments:
  wildguard          WildGuard classification benchmark 
  toxicchat          ToxicChat classification benchmark 
  toxicchat-downcast ToxicChat downcast ablation
  sst2               SST-2 classification benchmark
  sst2-downcast      SST-2 downcast ablation
  imdb               IMDB classification benchmark
  emotion            Emotion classification benchmark

Examples:
  python experiments.py sst2
  python experiments.py toxicchat --model-name meta-llama/Llama-3.2-1B-Instruct
        """
    )
    
    parser.add_argument("experiment", choices=list(EXPERIMENTS.keys()),
                        help="Experiment to run")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL,
                        help=f"Model name (default: {DEFAULT_MODEL})")
    
    args = parser.parse_args()
    
    setup_environment()
    
    print(f"Running experiment: {args.experiment}")
    print(f"Model: {args.model_name}")
    
    experiment_fn = EXPERIMENTS[args.experiment]
    results = experiment_fn(model_name=args.model_name)
    
    print_results(results)


if __name__ == "__main__":
    main()

