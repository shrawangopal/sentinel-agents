from typing import Any, Dict
from .base import Agent, AgentResult

class CriticAgent(Agent):
    name = "critic"

    def run(self, state: Dict[str, Any]) -> AgentResult:
        draft: str = state["draft_answer"]

        # Minimal checks:
        has_citations = "Citations:" in draft and "| " in draft
        too_short = len(draft.strip()) < 80

        if not has_citations:
            return AgentResult(ok=False, data={"final_answer": draft}, notes="Missing citations section.")
        if too_short:
            return AgentResult(ok=False, data={"final_answer": draft}, notes="Answer too short.")

        # If passes, mark as final
        return AgentResult(ok=True, data={"final_answer": draft}, notes="Answer validated.")

