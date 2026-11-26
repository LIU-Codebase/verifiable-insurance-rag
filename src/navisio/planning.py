from dataclasses import replace
from typing import Protocol

from .models import Document, Query
from .retrieval import understand


class QueryPlanner(Protocol):
    def plan(self, question: str, documents: list[Document]) -> Query: ...


class DeterministicPlanner:
    def plan(self, question: str, documents: list[Document]) -> Query:
        query = understand(question, documents)
        topics = set(query.topics)
        tasks = []
        mapping = {
            "notification": "notification_requirement",
            "deadline": "condition",
            "indemnity formula": "indemnity_formula",
            "trigger": "condition",
            "exceptions": "exception",
            "exclusions": "exclusion",
            "deductible": "deductible",
            "percentage excess": "deductible",
            "limit": "limit",
            "optional cover": "optional_guarantee",
            "territory": "condition",
        }
        tasks.extend(role for topic, role in mapping.items() if topic in topics)
        if topics & {"basic coverage", "coverage scope", "all risks", "named perils"}:
            tasks.extend(
                (
                    "coverage",
                    "insured_events",
                    "exclusion",
                    "optional_guarantee",
                    "limit",
                    "exception",
                )
            )
        if "exclusions" in topics:
            tasks.append("exception")
        if "business interruption" in query.sections:
            tasks.append("condition")
        return replace(query, investigations=tuple(dict.fromkeys(tasks)))
