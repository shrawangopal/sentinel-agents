from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from .base import Agent, AgentResult
from ..models.biencoder import BiEncoder, pack_embeddingbag_inputs
from ..utils.hashing import hashed_token_ids
from ..utils.io import read_jsonl

class RetrieverAgent(Agent):
    name = "retriever"

    def _load_model(self, model_path: str) -> BiEncoder:
        ckpt = torch.load(model_path, map_location="cpu")
        model = BiEncoder(ckpt["vocab_size"], ckpt["embed_dim"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    def build_index(self, chunks: List[Dict[str, Any]], model: BiEncoder, cfg) -> Dict[str, Any]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        # embed all chunks in batches
        embs = []
        metas = []

        bs = 128
        with torch.no_grad():
            for i in range(0, len(chunks), bs):
                batch = chunks[i:i+bs]
                tok = [hashed_token_ids(c["text"], cfg.vocab_size) for c in batch]
                ids, offsets = pack_embeddingbag_inputs(tok)
                vec = model.encode(ids.to(device), offsets.to(device)).cpu().numpy()
                embs.append(vec)
                for c in batch:
                    metas.append((c["chunk_id"], c["doc_id"], c["text"]))

        mat = np.vstack(embs).astype(np.float32)  # [N, D]
        # save
        np.savez(
            cfg.index_path,
            embeddings=mat,
            chunk_id=np.array([m[0] for m in metas]),
            doc_id=np.array([m[1] for m in metas]),
            text=np.array([m[2] for m in metas], dtype=object),
        )
        return {"index_path": cfg.index_path, "num_indexed": len(metas), "dim": mat.shape[1]}

    def retrieve(self, question: str, cfg) -> List[Dict[str, Any]]:
        # Load model + index
        model = self._load_model(cfg.model_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        db = np.load(cfg.index_path, allow_pickle=True)
        E = db["embeddings"]  # [N, D]
        chunk_ids = db["chunk_id"]
        doc_ids = db["doc_id"]
        texts = db["text"]

        # Embed query
        tok = [hashed_token_ids(question, cfg.vocab_size)]
        q_ids, q_offsets = pack_embeddingbag_inputs(tok)
        with torch.no_grad():
            q = model.encode(q_ids.to(device), q_offsets.to(device)).cpu().numpy()[0]  # [D]

        # Cosine similarity because vectors normalized
        scores = E @ q  # [N]
        topk = int(cfg.top_k)
        idx = np.argpartition(-scores, topk - 1)[:topk]
        idx = idx[np.argsort(-scores[idx])]

        out = []
        for j in idx:
            out.append({
                "chunk_id": str(chunk_ids[j]),
                "doc_id": str(doc_ids[j]),
                "score": float(scores[j]),
                "text": str(texts[j]),
            })
        return out

    def run(self, state: Dict[str, Any]) -> AgentResult:
        cfg = state["cfg"]
        question = state["question"]

        # Ensure we have index
        if state.get("force_rebuild_index", False) or not state.get("index_ready", False):
            chunks = read_jsonl(cfg.chunks_path)
            model = self._load_model(cfg.model_path)
            info = self.build_index(chunks, model, cfg)
        else:
            info = {"index_path": cfg.index_path}

        hits = self.retrieve(question, cfg)
        return AgentResult(ok=True, data={"retrieval": hits, "index_info": info})

