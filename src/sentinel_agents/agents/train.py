import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .base import Agent, AgentResult
from ..models.biencoder import BiEncoder, Batch, pack_embeddingbag_inputs, info_nce_loss
from ..utils.io import read_jsonl, write_jsonl
from ..utils.text import extract_headings, sentences

class TrainerAgent(Agent):
    name = "trainer"

    def _make_pairs(self, chunks: List[Dict[str, Any]], max_pairs: int = 800) -> List[Dict[str, Any]]:
        """
        Auto-generate training pairs:
          - question: heading-like or "What is X" style from chunk sentence
          - positive passage: the chunk itself
        This is simple, but enough to train a working retrieval embedding model for small repos.
        """
        pairs: List[Dict[str, Any]] = []
        rnd = random.Random(0)

        for row in chunks:
            text = row["text"]
            # Make Q from headings if markdown-like
            hs = extract_headings(text)
            for h in hs[:2]:
                pairs.append({"question": f"What is {h}?", "pos_chunk_id": row["chunk_id"]})

            # Make Q from first sentence
            sents = sentences(text)
            if sents:
                first = sents[0]
                # heuristic prompt
                q = f"What does this mean: {first[:120]}?"
                pairs.append({"question": q, "pos_chunk_id": row["chunk_id"]})

            if len(pairs) >= max_pairs:
                break

        rnd.shuffle(pairs)
        return pairs[:max_pairs]

    def run(self, state: Dict[str, Any]) -> AgentResult:
        cfg = state["cfg"]
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Repro
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        chunks = read_jsonl(cfg.chunks_path)
        if not chunks:
            return AgentResult(ok=False, data={}, notes="No chunks found. Ingest first.")

        # Build lookup
        chunk_by_id = {c["chunk_id"]: c for c in chunks}

        # Make training pairs
        pairs = self._make_pairs(chunks)
        write_jsonl(cfg.train_pairs_path, pairs)

        # Prepare training data as token id lists (hashed later in pipeline)
        from ..utils.hashing import hashed_token_ids

        q_tok: List[List[int]] = []
        p_tok: List[List[int]] = []

        for ex in pairs:
            q_tok.append(hashed_token_ids(ex["question"], cfg.vocab_size))
            p_tok.append(hashed_token_ids(chunk_by_id[ex["pos_chunk_id"]]["text"], cfg.vocab_size))

        # Model
        model = BiEncoder(cfg.vocab_size, cfg.embed_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        # Training loop
        model.train()
        n = len(q_tok)
        indices = list(range(n))

        for epoch in range(cfg.epochs):
            random.shuffle(indices)
            total_loss = 0.0
            steps = 0

            for i in tqdm(range(0, n, cfg.batch_size), desc=f"epoch {epoch+1}/{cfg.epochs}"):
                batch_idx = indices[i:i+cfg.batch_size]
                qb = [q_tok[j] for j in batch_idx]
                pb = [p_tok[j] for j in batch_idx]

                q_ids, q_offsets = pack_embeddingbag_inputs(qb)
                p_ids, p_offsets = pack_embeddingbag_inputs(pb)

                batch = Batch(
                    q_ids=q_ids.to(device),
                    q_offsets=q_offsets.to(device),
                    p_ids=p_ids.to(device),
                    p_offsets=p_offsets.to(device),
                )

                q_vec, p_vec = model(batch)
                loss = info_nce_loss(q_vec, p_vec)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                total_loss += float(loss.item())
                steps += 1

            avg = total_loss / max(steps, 1)
            # small note in stdout
            print(f"[trainer] epoch={epoch+1} avg_loss={avg:.4f}")

        # Save
        torch.save(
            {"state_dict": model.state_dict(), "vocab_size": cfg.vocab_size, "embed_dim": cfg.embed_dim},
            cfg.model_path,
        )

        return AgentResult(
            ok=True,
            data={
                "train_pairs_path": cfg.train_pairs_path,
                "num_pairs": len(pairs),
                "model_path": cfg.model_path,
                "device": device,
            },
            notes="Bi-encoder trained and saved.",
        )

