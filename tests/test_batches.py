import json
from dataclasses import replace

import pytest
from test_comparison import ev

from navisio.batched import (
    Budget,
    batched_replay,
    cost,
    neighbours,
    packages,
    paragraphs,
)
from navisio.frozen import FrozenInput
from navisio.models import EvidenceLink
from navisio.provider import Completion, Settings


def input_data():
    base = ev(
        "a",
        "18",
        "Charge",
        "Each crate is subject to an excess of 17 crowns.",
        "Transit",
    )
    gate = ev(
        "a",
        "19",
        "Election",
        "The crate extension requires the member's signature.",
        "Transit",
    )
    base = replace(
        base, related_evidence=(EvidenceLink(gate.evidence_id, "explicit reference"),)
    )
    other = ev(
        "b",
        "18",
        "Base",
        "The laboratory purse covers the repair of a lens.",
        "Instruments",
    )
    return FrozenInput(
        "hash", "revision", "Compare the wording.", ("a", "b"), {}, (base, gate, other)
    )


class Fake:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.requests = []

    def complete(self, messages, schema, settings):
        payload = json.loads(messages[1]["content"])
        self.requests.append(payload)
        outcome = next(self.outcomes)
        if outcome == "offline":
            raise ConnectionError("offline")
        if outcome == "truncated":
            return Completion("{", "length", {})
        if outcome == "malformed":
            return Completion("[]", "stop", {})
        primary = payload["target"][0]["id"]
        fact = {
            "primary": primary,
            "concept": "charge",
            "value": None,
            "qualifications": [],
            "missing_information": [],
        }
        if outcome == "context" and payload["context"]:
            fact["qualifications"] = [
                {
                    "role": "activation",
                    "scope": "uncertain",
                    "span": payload["context"][0]["id"],
                }
            ]
        if outcome == "foreign":
            fact["primary"] = "outside-the-request"
        if outcome == "invented":
            fact["value"] = "999"
        return Completion(
            json.dumps({"facts": [fact, fact], "abstentions": []}), "stop", {}
        )


@pytest.mark.parametrize("first", ["truncated", "malformed", "foreign", "invented"])
def test_retry_recovers_audits_bindings_and_merges_duplicates(first):
    frozen = input_data()
    provider = Fake([first, "context", "ok", "ok"])
    journal = []
    result = batched_replay(
        frozen,
        "both",
        provider,
        Settings("demo", max_tokens=400),
        Budget(),
        journal.append,
    )
    assert len(journal) == 3 and result["all_batches_audited"]
    assert len(provider.requests) == 4
    a, b = result["products"]
    assert len(a["accepted"]) == 2 and len(b["accepted"]) == 1
    fact = a["accepted"][0]
    assert (
        fact["semantic_verification"] == "not_checked"
        and fact["qualifications"][0]["scope"] == "uncertain"
    )
    assert fact["supporting_evidence_ids"] == [
        e.evidence_id for e in frozen.evidence[:2]
    ]
    assert all("p3" not in str(p["context"]) for p in provider.requests[:3])
    assert len(a["batches"][0]["attempts"]) == 2
    assert all(len(row["unprocessed"]) == 0 for row in (a, b))


def test_exhausted_retry_and_provider_errors_remain_visible():
    frozen = input_data()
    provider = Fake(["truncated", "malformed", "offline", "ok"])
    result = batched_replay(
        frozen, "llm", provider, Settings("demo", max_tokens=400), Budget()
    )
    a, b = result["products"]
    assert (
        not result["all_batches_audited"]
        and a["status"] == "partial"
        and b["status"] == "audited"
    )
    assert {u["evidence_id"] for u in a["unprocessed"]} == {
        e.evidence_id for e in frozen.evidence[:2]
    }
    assert a["batches"][1]["attempts"][0]["error"] == "ConnectionError: offline"
    assert len(a["batches"][1]["attempts"]) == 1 and len(provider.requests) == 4


def test_budget_counts_schema_question_and_generation_and_preserves_large_line():
    e = input_data().evidence[0]
    e = replace(e, quote="å" * 100 + "\n" + "β" * 100)
    spans = paragraphs(e, 1)
    limit = max(cost("What?", [s], []) for s in spans)
    batches = list(packages("What?", spans, [], limit))
    assert [len(target) for target, _, _ in batches] == [1, 1]
    assert all(cost("What?", a, b) <= limit and missing for a, b, missing in batches)
    frozen = replace(input_data(), evidence=(e,))
    result = batched_replay(
        frozen,
        "llm",
        Fake([]),
        Settings("demo", max_tokens=250),
        Budget(context_tokens=400),
    )
    a, b = result["products"]
    assert (
        a["unprocessed"][0]["reason"] == "input_budget_exceeded"
        and not a["batches"][0]["attempts"]
    )
    assert b["status"] == "no_input" and not result["all_batches_audited"]


def test_qualification_context_is_product_and_section_scoped():
    a, gate, b = input_data().evidence
    unrelated = replace(
        gate,
        evidence_id="different",
        section_heading="Unrelated",
        logical_segment_id="other",
    )
    assert neighbours(a, [a, unrelated, gate, b]) == [gate]


def test_token_counter_used_for_each_request_and_output_reserve():
    e = input_data().evidence[0]
    seen = []

    def counter(text):
        seen.append(json.loads(text))
        return 300

    s = paragraphs(e, 1)
    assert cost("Why?", s, [], counter) == 428
    messages, schema = seen[-1]
    assert "Previous response" in messages[0]["content"] and "properties" in schema
    assert next(packages("Why?", s, [], 428, counter))[0] == s


def test_cli_batched_budget_failure_durably_records_frozen_sources(tmp_path):
    from dataclasses import asdict
    from pathlib import Path

    from navisio.adapter import load_registry
    from navisio.cli import main
    from navisio.engine import Engine
    from navisio.frozen import freeze, save_new

    corpus = load_registry(Path("data/document_registry.json"))
    result = Engine(corpus).compare("avviso", list(corpus.documents), 1)
    bundle = freeze(asdict(result), {"mode": "lexical", "top_k": 1})
    frozen = tmp_path / "input.json"
    out = tmp_path / "attempt.json"
    save_new(frozen, bundle)
    assert (
        main(
            [
                "extract",
                "--mode",
                "both",
                "--batched",
                "--max-tokens",
                "200",
                "--context-tokens",
                "220",
                "--input",
                str(frozen),
                "--out",
                str(out),
            ]
        )
        == 1
    )
    review = json.loads(out.read_text())
    assert (
        not review["all_batches_audited"]
        and review["deterministic"]
        == json.loads(json.dumps(asdict(result)))["contract_facts"]
    )
    for record in out.with_name(out.name + ".batches").glob("*.json"):
        saved = json.loads(record.read_text())
        assert (
            saved["input_hash"] == bundle["input_hash"]
            and saved["batch"]["source_spans"]
        )


def test_schema_limits_runaway_output():
    from navisio.batched import compact_schema, parse_batch

    s = paragraphs(input_data().evidence[0], 1)
    reply = {
        "facts": [],
        "abstentions": [{"reason": "missing_evidence", "primary": s[0].key}] * 3,
    }
    with pytest.raises(ValueError, match="too many items"):
        parse_batch(json.dumps(reply), compact_schema(s, []), s, [])


def test_matching_local_tokenizer_file(tmp_path):
    from navisio.batched import local_token_counter

    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "crate": 1}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=1)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    assert local_token_counter(path)("crate crate crate") == 3
