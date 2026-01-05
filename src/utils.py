import os
import random

import numpy as np
import torch
import yaml
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from transformers import LlamaConfig

from .probe import LayerwiseAttentionProbe

def set_seed(n: int = 42):
    """Set seeds for reproducibility."""
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed(n)
    torch.cuda.manual_seed_all(n)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8" 
    torch.use_deterministic_algorithms(True)


def load_hyperparameters(yaml_path):
    """Load hyperparameters from a YAML file and convert to proper types."""
    with open(yaml_path, 'r') as f:
        params = yaml.safe_load(f)
    
    optimizer_map = {
        'AdamW': AdamW,
        'SGD': SGD
    }
    optimizer_name = params.get('optimizer_class')
    if optimizer_name not in optimizer_map:
        raise ValueError(
            f"Unknown optimizer_class: {optimizer_name}. "
            f"Supported: {list(optimizer_map.keys())}"
        )
    params['optimizer_class'] = optimizer_map[optimizer_name]
    
    scheduler_map = {
        'CosineAnnealingLR': CosineAnnealingLR,
        'StepLR': StepLR
    }
    scheduler_name = params['scheduler']['class']
    if scheduler_name not in scheduler_map:
        raise ValueError(
            f"Unknown scheduler class: {scheduler_name}. "
            f"Supported: {list(scheduler_map.keys())}"
        )
    scheduler_class = scheduler_map[scheduler_name]
    scheduler_kwargs = params['scheduler']['kwargs']
    params['scheduler'] = (scheduler_class, scheduler_kwargs)
    
    return params


def load_probe_from_config(
    config_dir: str,
    model_dir: str,
    yaml_file: str,
    checkpoint_file: str,
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct",
    device: str = "cuda",
) -> LayerwiseAttentionProbe:
    """Load a probe from config and checkpoint files."""
    yaml_path = os.path.join(config_dir, yaml_file)
    checkpoint_path = os.path.join(model_dir, checkpoint_file)

    with open(yaml_path, 'r') as f:
        params = yaml.safe_load(f)

    base_cfg = LlamaConfig.from_pretrained(model_name)

    probe_kwargs = {
        'base_cfg': base_cfg,
        'num_classes': 1,
        'layer_indices': params.get("layer_indices"),
        'pooling_method': params.get("pooling_method", "max"),
        'attention_type': params.get("attention_type"),
    }

    if params.get("attention_type") == "qkv":
        probe_kwargs['attn_head_num'] = params["attn_head_num"]
        probe_kwargs['downcast'] = params["downcast"]

    probe = LayerwiseAttentionProbe(**probe_kwargs)
    probe.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    return probe.to(device).eval()



