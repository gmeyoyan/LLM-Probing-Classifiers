# Layer-wise Attention Probes

Code for [*A BERTology View of LLM Orchestrations: Token- and Layer-Selective Probes for Efficient Single-Pass Classification*](https://arxiv.org/abs/2601.13288).

We train lightweight attention-based probes on top of frozen LLM hidden states to do text classification in a single forward pass — no fine-tuning of the base model. Works across toxicity, sentiment, and emotion benchmarks.

## How it works

Two stages:

1. **Cache hidden states** — run the base LLM once over the dataset and save per-layer hidden states to disk.
2. **Train probes** — fit a small probe (pooling / tanh scoring attention / multi-head self-attention) on the cached states. Much faster than training on live LLM activations, and you can sweep probe variants without re-running the LLM.

## Setup

```bash
pip install -r requirements.txt
```

Paste your HuggingFace access token into `hf_token.txt` (needed to download gated models like Llama-3.2 and Gemma). You'll also need to accept each model's license on its HuggingFace page.


## Reproducing the paper
You need a GPU with enough VRAM to run the base model in bf16 (A100-80GB is comfortable for 20B+ models; a 3B model fits on much less).

**Step 1 — cache hidden states** (one-time, per model × dataset):

```bash
python process_hidden_states.py --dataset toxicchat
python process_hidden_states.py --dataset sst2
python process_hidden_states.py --dataset emotion
python process_hidden_states.py --dataset imdb
python process_hidden_states.py --dataset wildguard    # ⚠️ ~1.3 TB on disk
```

Default model is `meta-llama/Llama-3.2-3B-Instruct`. For the ToxicChat cross-model experiments:

```bash
python process_hidden_states.py --dataset toxicchat --model openai/gpt-oss-20b
python process_hidden_states.py --dataset toxicchat --model Qwen/Qwen3-30B-A3B-Instruct-2507
```

**Step 2 — train probes:**

```bash
python experiments.py toxicchat
python experiments.py sst2
python experiments.py emotion
python experiments.py imdb
python experiments.py wildguard
```

For ToxicChat with non-default models pass `--model-name` (must match step 1):

```bash
python experiments.py toxicchat --model-name openai/gpt-oss-20b
python experiments.py toxicchat --model-name Qwen/Qwen3-30B-A3B-Instruct-2507
```

Downcast ablations (Llama only):

```bash
python experiments.py toxicchat-downcast
python experiments.py sst2-downcast
```

Each experiment runs 3 seeds (42, 43, 44). Results land in `results/<Dataset>/<model_slug>/<variant>_summary.csv` with mean/std over seeds.

## Layout

- `configs/<Dataset>/<model_slug>/<variant>.yaml` — probe hyperparameters
- `src/` — probe architectures, training loop, data loaders
- `saved_hidden_states/<Dataset>/<model_slug>/` — cached activations (not in repo)
- `results/<Dataset>/<model_slug>/` — per-experiment CSVs

## Notes

- ToxicChat, SST2, and Emotion load everything into RAM — expect ~50 GB, ~30 GB, ~40 GB respectively for Llama-3.2-3B. IMDB and WildGuard stream from disk.
- ⚠️ **WildGuard hidden states are ~1.3 TB on disk** for Llama-3.2-3B. Make sure you have the space before running step 1 for that dataset.
