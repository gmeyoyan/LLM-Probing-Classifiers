from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from transformers import PretrainedConfig

class ScoringAttentionGate(nn.Module):
    """
    x: [batch, seq_len, hidden_size]  →  y: same shape,
    where y[b, t] = tanh(h[b, t] · w) * h[b, t]
    """
    def __init__(self, hidden_size: int, bias: bool = False):
        super().__init__()
        
        self.score = nn.Linear(hidden_size, 1, bias=bias)
        nn.init.xavier_uniform_(self.score.weight, gain=5/3) 

    def forward(
        self,
        x: torch.Tensor,                 # [batch_size, seq_len, hidden_size]
        mask: torch.Tensor | None = None  # [batch_size, seq_len]
    ):
        scores = torch.tanh(self.score(x)).squeeze(-1)   # [batch_size, seq_len]

        if mask is not None:
            scores = scores.masked_fill(mask==0, float("-inf"))
        
        return scores

# from https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, downcast=1, dropout=0.0, qkv_bias=False):
        super().__init__()

        assert embed_dim % downcast == 0,  "embed_dim must be divisible by downcast"
        self.inner_dim = embed_dim // downcast
        
        self.num_heads = num_heads
        assert self.inner_dim % num_heads == 0, "inner_dim must be divisible by num_heads"        

        self.head_dim = self.inner_dim // num_heads
        self.embed_dim = embed_dim
        self.qkv = nn.Linear(embed_dim, 3 * self.inner_dim, bias=qkv_bias)
        
        self.proj = nn.Linear(self.inner_dim, embed_dim)
        self.dropout = dropout

    def forward(self, x, attention_mask=None):
        batch_size, num_tokens, embed_dim = x.shape

        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        queries, keys, values = qkv

        use_dropout = 0. if not self.training else self.dropout

        if attention_mask is not None:
            attn_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
        else:
            attn_mask = None


        context_vec = nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=attn_mask, dropout_p=use_dropout, is_causal=False)

        context_vec = (
            context_vec       # (b, num_heads, num_tokens, head_dim)
                .transpose(1, 2)   # → (b, num_tokens, num_heads, head_dim)
                .contiguous()     
                .view(batch_size, num_tokens, self.num_heads * self.head_dim) # → (b, num_tokens, inner_dim)  con  inner_dim = num_heads · head_dim
        )
        context_vec = self.proj(context_vec)

        return context_vec


class LayerwiseAttentionProbe(nn.Module):
    """Layer‑wise probing head with optional attention mechanisms.

    Args:
        base_cfg: Llama model config (only needs hidden_size and num_hidden_layers fields).
        num_classes: Number of target classes for the logit head.
        layer_indices: Subset of layers (0‑indexed, inclusive of embeddings) to probe. None → all.
        attention_type: None | 'tanh' | 'qkv'. Type of aggregation mechanism to use.  
        pooling_method: 'mean' | 'max' token/layer pooling.
        attn_head_num: Number of attention heads (required only for 'qkv' attention).
        downcast: Downcast factor for attention dimension (required only for 'qkv' attention).
    """

    def __init__(
        self,
        base_cfg: PretrainedConfig,
        num_classes: int,
        layer_indices: Optional[Sequence[int]] = None,
        attention_type: Optional[str] = None,
        pooling_method: str = "max",
        attn_head_num: Optional[int] = None,
        downcast: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.hidden_size: int = base_cfg.hidden_size
        self.all_indices = (
            list(layer_indices)
            if layer_indices is not None
            else list(range(base_cfg.num_hidden_layers + 1))
        )
        self.n_layers = len(self.all_indices)
        
        valid_types = {None, "tanh", "qkv"}
        if attention_type not in valid_types:
            raise ValueError(
                f"attention_type must be one of {valid_types}, got {attention_type}"
            )
        self.attention_type = attention_type

        # Validate qkv-specific parameters
        if self.attention_type == "qkv":
            if attn_head_num is None:
                raise ValueError("attn_head_num must be specified when using 'qkv' attention_type")
            if downcast is None:
                raise ValueError("downcast must be specified when using 'qkv' attention_type")
        
        self.attn_head_num = attn_head_num
        self.downcast = downcast

        if pooling_method not in {"mean", "max"}:
            raise ValueError("pooling_method must be 'mean' or 'max'")
        self.pooling_method = pooling_method

        # ───────────────────────────────────── modules
        if self.attention_type == "tanh":
            self.token_attention = nn.ModuleList(
                [ScoringAttentionGate(self.hidden_size) for _ in range(self.n_layers)]
            )
            self.layer_attention = ScoringAttentionGate(self.hidden_size)

        elif self.attention_type == "qkv":
            # Token‑level self‑attention
            self.token_attention = nn.ModuleList(
                [
                    SelfAttention(
                        embed_dim = self.hidden_size,
                        num_heads = self.attn_head_num,
                        downcast = self.downcast,
                        dropout   = 0
                    )
                    for _ in range(self.n_layers)
                ]
            )
            # Layer‑level self‑attention
            self.layer_attention = SelfAttention(
                embed_dim = self.hidden_size,
                num_heads = self.attn_head_num,
                downcast = self.downcast,                
                dropout   = 0
            )

        self.mlp = nn.Linear(self.hidden_size, num_classes)

        self.float()

    def forward(
        self,
        batched_states: torch.Tensor,
        mask: torch.Tensor,
        return_layer_attention: bool = False,
    ):
        """Compute logits from batched hidden states.

        Args:
            batched_states: Tensor of shape (B, L, S, H) containing all layer hidden states.
            mask: BoolTensor of shape (B, S) where True = valid token, False = padding.
            return_layer_attention: Return layer-wise attention weights (only for 'tanh').
        """
        mask = mask.bool()
        mask_expanded = mask.unsqueeze(-1)  # [B, S, 1] 
        layer_vectors: List[torch.Tensor] = []
        layer_scores_out: Optional[torch.Tensor] = None

        if max(self.all_indices) >= batched_states.size(1):
            raise IndexError("layer_indices contain layers that are not present in batched_states")

        if self.attention_type == "tanh":

            for idx, layer_idx in enumerate(self.all_indices):
                x = batched_states[:, layer_idx, :, :].to(torch.float32)  
                
                scores = self.token_attention[idx](x, mask)             # [B,S]
                weights = torch.softmax(scores, dim=1).unsqueeze(-1)    # [B,S,1]
                pooled = (weights * x).sum(dim=1)                       # [B,H]
                
                layer_vectors.append(pooled)        # [L, B, H]

            # LAYER-LEVEL ATTENTION
            z = torch.stack(layer_vectors, dim=1)  # [B, L, H]
            scores = self.layer_attention(z, None)                # [B, L]
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B, L, 1]
            pooled = (weights * z).sum(dim=1)                     # [B, H]

            layer_scores_out = scores

        elif self.attention_type == "qkv":
            layer_vectors = []

            for idx, layer_idx in enumerate(self.all_indices):
                x = batched_states[:, layer_idx, :, :].to(torch.float32)  

                x_masked = x.masked_fill(~mask_expanded, 0.0)  
                attn_out = self.token_attention[idx](x_masked, attention_mask=mask)  

                if self.pooling_method == "mean":
                    denom = mask.sum(dim=1, keepdim=True).clamp(min=1)  
                    pooled = (attn_out * mask_expanded).sum(dim=1) / denom  
                else:
                    pooled = attn_out.masked_fill(~mask_expanded, -torch.inf).max(dim=1).values  

                layer_vectors.append(pooled)

            # LAYER-LEVEL ATTENTION
            z = torch.stack(layer_vectors, dim=1)  # (B, L, H)
            layer_attn_out = self.layer_attention(z)  # (B, L, H)

            if self.pooling_method == "mean":
                pooled = layer_attn_out.mean(dim=1)
            else: 
                pooled = layer_attn_out.max(dim=1).values

            layer_scores_out = None 

        else:

            for idx, layer_idx in enumerate(self.all_indices):
                x = batched_states[:, layer_idx, :, :].to(torch.float32)  

                if self.pooling_method == "mean":
                    summed = (x * mask_expanded).sum(dim=1)  
                    lengths = mask_expanded.sum(dim=1).clamp(min=1.0)  
                    layer_vectors.append(summed / lengths)
                else:
                    neg_inf = -torch.finfo(x.dtype).max
                    masked = x.masked_fill(~mask_expanded, neg_inf)  
                    layer_vectors.append(masked.max(dim=1).values)
            
            # LAYER-LEVEL
            z = torch.stack(layer_vectors, dim=1)
            if z.size(1) == 1:
                pooled = z.squeeze(1)
            else:
                pooled = z.mean(dim=1) if self.pooling_method == "mean" else z.max(dim=1).values

        logits = self.mlp(pooled)
        if not return_layer_attention:
            layer_scores_out = None
        return (logits, layer_scores_out) if return_layer_attention else logits




