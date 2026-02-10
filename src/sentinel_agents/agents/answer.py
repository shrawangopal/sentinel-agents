from typing import Any, Dict, List
from .base import Agent, AgentResult

class AnswerAgent(Agent):
    name = "answerer"

    def run(self, state: Dict[str, Any]) -> AgentResult:
        question: str = state["question"]
        hits: List[Dict[str, Any]] = state["retrieval"]

        if not hits:
            return AgentResult(ok=False, data={}, notes="No retrieval hits.")

        # Simple extractive synthesis:
        # take the top chunks and provide a concise answer + citations
        bullets = []
        citations = []
        for h in hits:
            # pick the first ~240 chars from each chunk as supporting evidence
            snippet = h["text"].strip()
            snippet = snippet[:240] + ("..." if len(snippet) > 240 else "")
            bullets.append(f"- {snippet}")
            citations.append(f"[{h['doc_id']} | {h['chunk_id']}]")

        answer = (
            f"Question: {question}\n\n"
            "Answer (extractive, from your docs):\n"
            + "\n".join(bullets)
            + "\n\nCitations:\n"
            + "\n".join(f"- {c}" for c in citations)
        )

        return AgentResult(ok=True, data={"draft_answer": answer})

