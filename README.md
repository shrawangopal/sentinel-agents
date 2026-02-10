# sentinel-agents
A GitHub-ready multi-agent system that trains a PyTorch bi-encoder to retrieve relevant document chunks, then answers questions with citations.

## What you get
- Multi-agent orchestration:
  - PlannerAgent: decides the plan
  - IngestorAgent: loads and chunks docs
  - TrainerAgent: trains a PyTorch bi-encoder retrieval model (InfoNCE)
  - RetrieverAgent: builds an embedding index + retrieves top-k chunks
  - AnswerAgent: extractive answer synthesis
  - CriticAgent: enforces citations + sanity checks
- No paid APIs. Runs fully local.
- Saves artifacts in `artifacts/`.

## Quickstart
```bash
python -m venv .venv
# Windows:
# .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

python scripts/demo.py

