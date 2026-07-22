"""The farm's shared memory: an append-only, unconditionally-written log of
every idea and its verdict.

Guardrail mapping:
- "hide failed tests" is impossible because ManagerAgent commits every
  ScoreCard it produces -- pass or fail -- with no conditional path that
  skips writing.
- "modify evaluation data or results" is impossible for agents because
  ``commit`` is manager-only; agents only ever see ``public_history``, which
  returns plain-dict copies with no route back to the stored objects.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..evaluation.scorer import ScoreCard
from ..models import Idea
from ..permissions import manager_only


@dataclass(frozen=True)
class MemoryEntry:
    idea: Idea
    scorecard: ScoreCard
    survived: bool
    generation: int
    agent_id: str


class SharedMemory:
    def __init__(self, path: Optional[Path] = None):
        self._entries: List[MemoryEntry] = []
        self._path = path
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text("")  # fresh log per run, for reproducible demos

    @manager_only
    def commit(self, entry: MemoryEntry) -> None:
        self._entries.append(entry)
        if self._path is not None:
            with self._path.open("a") as f:
                f.write(json.dumps(self._entry_to_json(entry)) + "\n")

    def all_ideas(self) -> List[Idea]:
        """Full-fidelity read access for the (manager-side) Evaluator's
        novelty comparisons. Returns the actual Idea objects, which are
        themselves frozen/immutable, so callers cannot corrupt farm state."""
        return [e.idea for e in self._entries]

    def get_idea(self, idea_id: str) -> Optional[Idea]:
        for e in self._entries:
            if e.idea.id == idea_id:
                return e.idea
        return None

    def public_history(self, limit: Optional[int] = None) -> tuple:
        """Read-only summaries safe to hand to Money-Making Agents for
        inspiration. Plain dict copies -- no reference to internal state."""
        entries = self._entries[-limit:] if limit else self._entries
        return tuple(
            {
                **e.idea.summary(),
                "composite_score": round(e.scorecard.composite, 4),
                "survived": e.survived,
            }
            for e in entries
        )

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _entry_to_json(entry: MemoryEntry) -> Dict:
        idea = asdict(entry.idea)
        idea["category"] = entry.idea.category.value
        idea["mutation_type"] = entry.idea.mutation_type.value
        return {
            "idea": idea,
            "composite_score": entry.scorecard.composite,
            "components": entry.scorecard.components,
            "survived": entry.survived,
            "generation": entry.generation,
            "agent_id": entry.agent_id,
        }
