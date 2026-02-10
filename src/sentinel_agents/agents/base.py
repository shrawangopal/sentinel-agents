from dataclasses import dataclass
from typing import Any, Dict

@dataclass
class AgentResult:
    ok: bool
    data: Dict[str, Any]
    notes: str = ""

class Agent:
    name: str = "agent"

    def run(self, state: Dict[str, Any]) -> AgentResult:
        raise NotImplementedError

