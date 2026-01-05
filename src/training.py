import gc
import os
from typing import Optional

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lightning_fabric.utilities.seed import seed_everything
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import LlamaConfig

from .hidden_states_loader import load_split_metadata, load_states_data
from .probe import LayerwiseAttentionProbe
from .utils import load_hyperparameters

class ProbeTrainingModule(pl.LightningModule):
    """Lightning module for layer-wise attention probe training."""

    def __init__(
        self,
        probe: torch.nn.Module,
        label_cols: list[str],
        learning_rate: float,
        optimizer_class: type,
        optimizer_kwargs: dict | None = None,
        scheduler_class: type | None = None,
        scheduler_kwargs: dict | None = None,
        classification_threshold: float = 0.5,
        use_class_weights: bool = False,
        pos_weight: torch.Tensor | None = None,
        eval_split_name: str = "val",
        num_classes: int = 1,
    ):
        super().__init__()
        self.probe = probe
        self.label_cols = list(label_cols)
        self.num_labels = len(self.label_cols)
        self.num_classes = num_classes

        self.lr = float(learning_rate)
        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.scheduler_class = scheduler_class
        self.scheduler_kwargs = scheduler_kwargs or {}

        self.threshold = float(classification_threshold)
        self.eval_split_name = eval_split_name

        if use_class_weights:
            if pos_weight is None:
                raise ValueError("pos_weight required when use_class_weights=True")
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

        self._reset_buffers()
        self.history = {"train": [], "eval": []}

    def _reset_buffers(self):
        """Reset all tracking buffers."""
        self._epoch_data = {
            "train": {"loss": [], "probs": [], "labels": []},
            "val": {"loss": [], "probs": [], "labels": []},
        }

    def forward(self, batched_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.probe(batched_states, mask)

    def _shared_step(self, batch):
        """Shared logic for train/val steps."""
        logits = self(batch["batched_states"], batch["mask"])
        labels = batch["labels"]
        
        if self.num_classes > 1:
            labels = labels.long().squeeze(-1) if labels.dim() > 1 else labels.long()
            loss = F.cross_entropy(logits, labels)
            probs = torch.softmax(logits, dim=-1)  # (B, num_classes)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=self.pos_weight
            )
            probs = torch.sigmoid(logits)
        
        return loss, probs, labels


    def _compute_metrics(self, probs: np.ndarray, labels: np.ndarray) -> dict:
        """Compute classification metrics on CPU using sklearn."""
        if self.num_classes > 1:
            y_true = labels.ravel() if labels.ndim > 1 else labels
            y_pred = probs.argmax(axis=1)  
            
            return {
                "f1": f1_score(y_true, y_pred, average='macro', zero_division=0),
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, average='macro', zero_division=0),
                "recall": recall_score(y_true, y_pred, average='macro', zero_division=0),
                "roc_auc": 0.0,  
                "pr_auc": 0.0,   
            }
        else:
            y_true = labels.ravel()
            y_prob = probs.ravel()
            y_pred = (y_prob >= self.threshold).astype(int)

            unique_labels = np.unique(y_true)
            can_compute_auc = len(unique_labels) > 1

            return {
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_true, y_prob) if can_compute_auc else 0.0,
                "pr_auc": average_precision_score(y_true, y_prob) if can_compute_auc else 0.0,
            }

    def _aggregate_epoch(self, split: str) -> dict:
        """Aggregate buffered data and compute epoch metrics."""
        buf = self._epoch_data[split]
        loss = float(np.mean(buf["loss"]))
        
        all_probs = np.concatenate(buf["probs"], axis=0)
        all_labels = np.concatenate(buf["labels"], axis=0)
        metrics = self._compute_metrics(all_probs, all_labels)
        
        return {"loss": loss, **metrics}

    def training_step(self, batch, batch_idx):
        loss, probs, labels = self._shared_step(batch)

        self._epoch_data["train"]["loss"].append(loss.detach().cpu().item())
        self._epoch_data["train"]["probs"].append(probs.detach().cpu().numpy())
        self._epoch_data["train"]["labels"].append(labels.detach().cpu().numpy())

        self.log("train/loss_step", loss, prog_bar=True)

        return loss

    def on_train_epoch_end(self):
        metrics = self._aggregate_epoch("train")

        self.log("train/loss", metrics["loss"], prog_bar=True)
        for k, v in metrics.items():
            if k != "loss":
                self.log(f"train/{k}", v, prog_bar=False)
        self.history["train"].append(metrics)

        self._epoch_data["train"] = {"loss": [], "probs": [], "labels": []}

    def validation_step(self, batch, batch_idx):
        loss, probs, labels = self._shared_step(batch)

        self._epoch_data["val"]["loss"].append(loss.detach().cpu().item())
        self._epoch_data["val"]["probs"].append(probs.detach().cpu().numpy())
        self._epoch_data["val"]["labels"].append(labels.detach().cpu().numpy())

        return loss

    def on_validation_epoch_end(self):
        metrics = self._aggregate_epoch("val")

        self.log(f"{self.eval_split_name}/loss", metrics["loss"], prog_bar=True)
        for k, v in metrics.items():
            if k != "loss":
                self.log(f"{self.eval_split_name}/{k}", v, prog_bar=False)

        self.history["eval"].append(metrics)
        self._epoch_data["val"] = {"loss": [], "probs": [], "labels": []}

    def configure_optimizers(self):
        opt = self.optimizer_class(
            self.probe.parameters(), lr=self.lr, **self.optimizer_kwargs
        )
        if self.scheduler_class is None:
            return opt
        sched = self.scheduler_class(opt, **self.scheduler_kwargs)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "epoch"},
        }



def build_probe(model_name: str, num_classes: int, params: dict):
    """Construct probe from params dict."""
    base_cfg = LlamaConfig.from_pretrained(model_name)
    
    kwargs = {
        "base_cfg": base_cfg,
        "num_classes": num_classes,
        "layer_indices": params.get("layer_indices"),
        "pooling_method": params.get("pooling_method", "max"),
        "attention_type": params.get("attention_type"),
    }
    
    if params.get("attention_type") == "qkv":
        kwargs["attn_head_num"] = params["attn_head_num"]
        kwargs["downcast"] = params["downcast"]
    
    return LayerwiseAttentionProbe(**kwargs)

def compute_pos_weight(dataset_dir: str, label_cols: list[str], merge_train_val: bool):
    train_meta = load_split_metadata(os.path.join(dataset_dir, "train"))
    if merge_train_val:
        val_meta = load_split_metadata(os.path.join(dataset_dir, "validation"))
        train_meta = pd.concat([train_meta, val_meta], ignore_index=True)
    
    y = train_meta[label_cols].values
    pos_rate = y.mean(axis=0)
    weights = (1 - pos_rate) / (pos_rate + 1e-6)
    return torch.tensor(weights, dtype=torch.float)


def compute_summary(seed_results: list[dict]) -> dict:
    """Compute mean/std across seeds."""
    metrics = ["f1", "pr_auc", "roc_auc", "accuracy"]
    summary = {}
    
    for m in metrics:
        values = [r["metrics"]["eval"][m] for r in seed_results]
        summary[f"eval_{m}_mean"] = float(np.mean(values))
        summary[f"eval_{m}_std"] = float(np.std(values))
    
    return summary


def save_summary_csv(results: dict, output_dir: str, prefix: str):
    rows = [{"config": k, **v["summary"]} for k, v in results.items()]
    df = pd.DataFrame(rows)
    path = os.path.join(output_dir, f"{prefix}_summary.csv")
    df.to_csv(path, index=False)
    print(f"Saved: {path}")




def run_experiment(
    dataset_dir: str,
    label_cols: list[str],
    dataset_type: str,
    merge_train_val: bool,
    num_classes: int,
    config_dir: str,
    config_files: list[str],
    model_name: str,
    seeds: list[int],
    output_dir: str,
    output_prefix: str,
    gradient_clip_value: float = 1.0,
    save_checkpoints: bool = False,  
    verbose: bool = False,
) -> dict:
    """
    Train probes across multiple configs and seeds.
    Returns a dict with results and summary statistics.     
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if save_checkpoints:
        model_save_dir = os.path.join(output_dir, "models")
        os.makedirs(model_save_dir, exist_ok=True)
    
    all_results = {}
    
    for config_file in config_files:
        config_name = os.path.splitext(config_file)[0]
        yaml_path = os.path.join(config_dir, config_file)
        params = load_hyperparameters(yaml_path)
        
        print(f"\n{'='*80}\nCONFIG: {config_name}\n{'='*80}")
        
        seed_results = []
        
        for seed in seeds:
            print(f"\n{'-'*40} SEED {seed} {'-'*40}")
            seed_everything(seed, workers=True)
            
            # Load data
            train_dl, val_dl, test_dl, _ = load_states_data(
                dataset_dir=dataset_dir,
                label_cols=label_cols,
                merge_train_val=merge_train_val,
                batch_size=params["batch_size"],
                dataset_type=dataset_type,
                verbose=verbose,
            )
            eval_dl = test_dl if merge_train_val else val_dl
            eval_name = "test" if merge_train_val else "val"
            
            # Build probe
            probe = build_probe(model_name, num_classes, params)
            print(f"Trainable params: {sum(p.numel() for p in probe.parameters() if p.requires_grad):,}")
            
            # Compute class weights if needed
            pos_weight = None
            if params.get("use_class_weights", False):
                pos_weight = compute_pos_weight(dataset_dir, label_cols, merge_train_val)
            
            # Setup Lightning module
            scheduler_class, scheduler_kwargs = params["scheduler"]
            probe_module = ProbeTrainingModule(
                probe=probe,
                label_cols=label_cols,
                learning_rate=params["learning_rate"],
                optimizer_class=params["optimizer_class"],
                optimizer_kwargs=params.get("optimizer_kwargs", {}),
                scheduler_class=scheduler_class,
                scheduler_kwargs=scheduler_kwargs,
                classification_threshold=params.get("classification_threshold", 0.5),
                use_class_weights=params.get("use_class_weights", False),
                pos_weight=pos_weight,
                eval_split_name=eval_name,
                num_classes=num_classes
            )
            
            # Train
            trainer = pl.Trainer(
                max_epochs=params["num_epochs"],
                accelerator="gpu",
                devices=1,
                deterministic=True,
                gradient_clip_val=gradient_clip_value,
                logger=False,
                enable_checkpointing=False,
                enable_model_summary=False,
                log_every_n_steps=50,
            )
            trainer.fit(probe_module, train_dataloaders=train_dl, val_dataloaders=eval_dl)
            
            # Extract final metrics
            final_metrics = {
                "train": probe_module.history["train"][-1],
                "eval": probe_module.history["eval"][-1],
                #"log_dir": logger.log_dir,
            }
            
            # Save model
            if save_checkpoints:
                save_path = os.path.join(model_save_dir, f"{output_prefix}_{config_name}_seed{seed}.pt")
                torch.save(probe_module.probe.state_dict(), save_path)    

            seed_results.append({"seed": seed, "metrics": final_metrics})
            
            # Cleanup
            del probe_module, probe, trainer, train_dl, val_dl, test_dl
            torch.cuda.empty_cache()
            gc.collect()
        
        # Aggregate across seeds
        all_results[config_name] = {
            "seed_results": seed_results,
            "summary": compute_summary(seed_results),
        }
    
    # Save summary CSV
    save_summary_csv(all_results, output_dir, output_prefix)
    
    return all_results
