from typing import Any, Dict

from .config import Config
from .agents.planner import PlannerAgent
from .agents.ingest import IngestorAgent
from .agents.train import TrainerAgent
from .agents.retrieve import RetrieverAgent
from .agents.answer import AnswerAgent
from .agents.critic import CriticAgent

def run_pipeline(docs_dir: str, question: str, force_rebuild_index: bool = True) -> Dict[str, Any]:
    cfg = Config()
    state: Dict[str, Any] = {
        "cfg": cfg,
        "docs_dir": docs_dir,
        "question": question,
        "force_rebuild_index": force_rebuild_index,
        "index_ready": False,
    }

    # Planner
    planner = PlannerAgent()
    plan_res = planner.run(state)
    state.update(plan_res.data)

    # Ingest
    ingestor = IngestorAgent()
    ing_res = ingestor.run(state)
    if not ing_res.ok:
        return {"ok": False, "error": ing_res.notes}
    state.update(ing_res.data)

    # Train
    trainer = TrainerAgent()
    tr_res = trainer.run(state)
    if not tr_res.ok:
        return {"ok": False, "error": tr_res.notes}
    state.update(tr_res.data)

    # Retrieve (also builds index)
    retriever = RetrieverAgent()
    ret_res = retriever.run(state)
    if not ret_res.ok:
        return {"ok": False, "error": ret_res.notes}
    state["index_ready"] = True
    state.update(ret_res.data)
    state["retrieval"] = ret_res.data["retrieval"]

    # Answer
    answerer = AnswerAgent()
    ans_res = answerer.run(state)
    if not ans_res.ok:
        return {"ok": False, "error": ans_res.notes}
    state.update(ans_res.data)

    # Critic
    critic = CriticAgent()
    crit_res = critic.run(state)
    state.update(crit_res.data)

    return {
        "ok": crit_res.ok,
        "notes": crit_res.notes,
        "final_answer": state.get("final_answer", state.get("draft_answer", "")),
        "artifacts": {
            "chunks_path": cfg.chunks_path,
            "train_pairs_path": cfg.train_pairs_path,
            "model_path": cfg.model_path,
            "index_path": cfg.index_path,
        },
        "retrieval_preview": state.get("retrieval", [])[: cfg.top_k],
    }

