import os
from typing import Any, Dict, List

from .base import Agent, AgentResult
from ..utils.text import split_into_chunks, normalize
from ..utils.io import write_jsonl, ensure_dir

class IngestorAgent(Agent):
    name = "ingestor"

    def run(self, state: Dict[str, Any]) -> AgentResult:
        docs_dir: str = state["docs_dir"]
        cfg = state["cfg"]

        ensure_dir(cfg.artifacts_dir)

        all_rows: List[Dict[str, Any]] = []
        for root, _, files in os.walk(docs_dir):
            for fn in files:
                if not fn.lower().endswith((".md", ".txt")):
                    continue
                path = os.path.join(root, fn)
                with open(path, "r", encoding="utf-8") as f:
                    raw = f.read()

                chunks = split_into_chunks(raw, cfg.chunk_chars, cfg.chunk_overlap)
                for i, (s, e, chunk) in enumerate(chunks):
                    all_rows.append({
                        "doc_id": os.path.relpath(path, docs_dir).replace("\\", "/"),
                        "chunk_id": f"{os.path.relpath(path, docs_dir).replace('\\', '/') }::chunk{i}",
                        "start_char": s,
                        "end_char": e,
                        "text": normalize(chunk),
                    })

        write_jsonl(cfg.chunks_path, all_rows)
        return AgentResult(ok=True, data={"num_chunks": len(all_rows), "chunks_path": cfg.chunks_path})

