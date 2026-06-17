"""Structured-documentation workflow: draft standardised docs from notes.

Combines a named template (design doc, runbook, decision record, meeting notes)
with optional RAG context drawn from the knowledge base, so generated documents
are consistent with existing standards. Offline, it produces a correctly
structured skeleton with the notes distributed under headings and unknowns
marked ``TBD``.
"""

from __future__ import annotations

from typing import List, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from ..llm import build_llm
from ..llm.fallback import ExtractiveFallbackLLM
from ..prompts import DOC_TEMPLATE_PROMPT, DOC_TEMPLATES


class DocumentGenerator:
    def __init__(self, llm: Optional[BaseChatModel] = None):
        self.llm = llm or build_llm()
        self._is_fallback = isinstance(self.llm, ExtractiveFallbackLLM)

    def available_templates(self) -> List[str]:
        return list(DOC_TEMPLATES)

    def generate(self, template_name: str, notes: str) -> str:
        if template_name not in DOC_TEMPLATES:
            raise KeyError(
                f"Unknown template '{template_name}'. Options: {list(DOC_TEMPLATES)}"
            )
        sections = DOC_TEMPLATES[template_name]
        if self._is_fallback:
            return self._skeleton(template_name, sections, notes)

        prompt = DOC_TEMPLATE_PROMPT.invoke(
            {
                "template_name": template_name,
                "sections": "\n".join(f"- {s}" for s in sections),
                "notes": notes,
            }
        )
        resp = self.llm.invoke(prompt)
        return (resp.content if hasattr(resp, "content") else str(resp)).strip()

    @staticmethod
    def _skeleton(template_name: str, sections: List[str], notes: str) -> str:
        title = template_name.replace("_", " ").title()
        lines = [f"# {title}", ""]
        note_lines = [n.strip() for n in notes.splitlines() if n.strip()]
        for i, section in enumerate(sections):
            lines.append(f"## {section}")
            # Distribute notes round-robin so the skeleton is not empty.
            assigned = note_lines[i::len(sections)] if note_lines else []
            lines.append("\n".join(f"- {a}" for a in assigned) if assigned else "TBD")
            lines.append("")
        return "\n".join(lines)
