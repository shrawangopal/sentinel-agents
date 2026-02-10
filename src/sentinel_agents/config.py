from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # Hashing trick vocabulary size
    vocab_size: int = 8192

    # Chunking
    chunk_chars: int = 450
    chunk_overlap: int = 80

    # Training
    embed_dim: int = 256
    batch_size: int = 64
    epochs: int = 6
    lr: float = 2e-3
    weight_decay: float = 1e-4
    seed: int = 42

    # Retrieval
    top_k: int = 4

    # Paths
    artifacts_dir: str = "artifacts"
    chunks_path: str = "artifacts/chunks.jsonl"
    train_pairs_path: str = "artifacts/train_pairs.jsonl"
    model_path: str = "artifacts/biencoder.pt"
    index_path: str = "artifacts/index.npz"

