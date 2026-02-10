from typing import Any, Dict
from .base import Agent, AgentResult

class PlannerAgent(Agent):
    name = "planner"

    def run(self, state: Dict[str, Any]) -> AgentResult:
        plan = [
            "ingest_docs",
            "make_training_pairs",
            "train_biencoder",
            "build_index",
            "retrieve",
            "answer",
            "critic",
        ]
        return AgentResult(ok=True, data={"plan": plan}, notes="Pipeline plan constructed.")

