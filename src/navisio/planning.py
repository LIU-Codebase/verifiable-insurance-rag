import re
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
        # Combine a payment subject with its intent, including unseen paraphrases.
        wording = question.casefold()
        payment = re.search(
            r"\b(?:premi(?:um|ums|o|i)|instal{1,2}ments?|rat[ae]|pagament[oi])\b",
            wording,
        )
        if payment and re.search(
            r"\bmiss(?:ed|es)?\b|overdue|unpaid|\blate\b|non[- ]?payment|suspend|suspension|lapse|grace|mora\b|sospes|mancato|non pag",
            wording,
        ):
            topics.add("premium_suspension")
        if payment and re.search(
            r"surcharge|loading|quarterly|semiannual|monthly|frequency|splitt?|maggiorazion|frazion|trimestral|semestral",
            wording,
        ):
            topics.add("instalment_pricing")
        premium_tasks = tuple(
            t for t in ("premium_suspension", "instalment_pricing") if t in topics
        )
        if not premium_tasks and "premium" in topics:
            premium_tasks = ("instalment_pricing",)
        if premium_tasks:
            return replace(
                query,
                topics=tuple(dict.fromkeys((*query.topics, *premium_tasks))),
                investigations=premium_tasks,
            )
        tasks = []
        mapping = {
            "notification": "notification_requirement",
            "deadline": "condition",
            "indemnity formula": "indemnity_formula",
            "trigger": "condition",
            "waiting period": "time_deductible",
            "indemnity period": "benefit_period",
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
            if topics & {"trigger", "indemnity formula"} or "indemnity" in query.terms:
                tasks = [
                    "underlying_loss",
                    "measurement",
                    "direct_payment",
                    "time_deductible",
                    "benefit_period",
                    "exclusion",
                    "optional_dependency",
                    "optional_guarantee",
                    *tasks,
                ]
            tasks.append("condition")
        return replace(query, investigations=tuple(dict.fromkeys(tasks)))
