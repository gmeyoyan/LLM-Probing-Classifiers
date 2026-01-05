# Layer-wise Attention Probes for LLMs

This repository contains code for training layer-wise attention probes on LLM hidden states for various classification tasks.

## Overview

The system works in two stages:
1. **Extract hidden states** from a base LLM on your datasets
2. **Train lightweight probes** on the cached hidden states

## Requirements

```bash
pip install -r requirements.txt
```

## Setup

1. **Hugging Face Token**: Modify `hf_token.txt` with your HF access token for model downloads.

## Step 1: Extract Hidden States

Extract hidden states from the base LLM and save them to disk:

```bash
python process_hidden_states.py --dataset <dataset_name>
```

**Available datasets:**
- `sst2` - SST-2 sentiment classification
- `toxicchat` - ToxicChat toxicity detection
- `emotion` - Emotion classification (6 classes)
- `imdb` - IMDB sentiment
- `wildguard` - WildGuard harm detection ⚠️ **~1.7 TB output size**

**Optional arguments:**
- `--model` - Model name (default: `meta-llama/Llama-3.2-3B-Instruct`)
- `--shard-size` - Samples per shard file
- `--batch-size` - Processing batch size
- `--max-length` - Max sequence length

**Example:**
```bash
python process_hidden_states.py --dataset sst2
python process_hidden_states.py --dataset toxicchat --batch-size 8
```

Hidden states will be saved to `./saved_hidden_states/<dataset>/<model>/`.

## Step 2: Run Experiments

Train probes using the cached hidden states:

```bash
python experiments.py <experiment_name>
```

**Available experiments:**
- `sst2` - SST-2 classification
- `sst2-downcast` - SST-2 downcast ablation study
- `toxicchat` - ToxicChat classification
- `toxicchat-downcast` - ToxicChat downcast ablation
- `emotion` - Emotion classification
- `imdb` - IMDB classification
- `wildguard` - WildGuard classification

**Optional arguments:**
- `--model-name` - Must match the model used in Step 1

**Examples:**
```bash
python experiments.py sst2
python experiments.py toxicchat --model-name meta-llama/Llama-3.2-1B-Instruct
```

Results are saved to `./results/<dataset>/` with:
- Summary CSV with mean/std metrics across seeds
- Trained model checkpoints (if `save_checkpoints=True`)

## Configuration

Probe architectures are defined in YAML files under `./configs/<dataset>/`:
- `pooling.yaml` - Simple pooling baseline
- `scoring_attention.yaml` - Tanh scoring attention
- `self_attention.yaml` - Multi-head self-attention
- `self_attention_downcast_*.yaml` - Downcast ablations

Edit these files to modify hyperparameters (learning rate, epochs, layer selection, etc.).

## Notes

- The system uses deterministic training for reproducibility
- Each experiment runs with 3 random seeds (42, 43, 44)
- WildGuard dataset processing generates ~1.7 TB of hidden states - ensure sufficient disk space
- You can test the code is working first with smaller datasets (SST-2, Emotion)
- ToxicChat, SST2 and Emotion are set up to be loaded on RAM. This will require at least 50GB free memory for ToxicChat, 40GB for Emotion, and 30GB for SST2. IMDB and Wildguard run as iterable datasets.
