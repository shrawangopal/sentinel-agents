from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Batch:
    q_ids: torch.Tensor        # [total_q_tokens]
    q_offsets: torch.Tensor    # [batch]
    p_ids: torch.Tensor        # [total_p_tokens]
    p_offsets: torch.Tensor    # [batch]

def pack_embeddingbag_inputs(token_id_lists: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    EmbeddingBag expects:
      - input: 1D concatenated token IDs
      - offsets: starting index of each sequence within input
    """
    offsets = []
    flat = []
    cur = 0
    for ids in token_id_lists:
        offsets.append(cur)
        flat.extend(ids if ids else [0])
        cur = len(flat)
    return torch.tensor(flat, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)

class BiEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # mean pooling by default in EmbeddingBag
        self.emb = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def encode(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids, offsets)        # [batch, embed_dim]
        x = self.proj(x)
        x = F.normalize(x, p=2, dim=-1)
        return x

    def forward(self, batch: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.encode(batch.q_ids, batch.q_offsets)
        p = self.encode(batch.p_ids, batch.p_offsets)
        return q, p

def info_nce_loss(q: torch.Tensor, p: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    In-batch negatives:
      q_i should match p_i.
      logits = q @ p^T / T
    """
    logits = (q @ p.T) / temperature  # [B, B]
    labels = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, labels)

