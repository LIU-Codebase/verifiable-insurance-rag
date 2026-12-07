import json
from dataclasses import asdict
from pathlib import Path

import pytest

from navisio.adapter import load_registry
from navisio.engine import Engine
from navisio.frozen import digest, freeze, unpack
from navisio.provider import Settings


@pytest.fixture(scope="module")
def snapshot():
    corpus = load_registry(Path("data/document_registry.json"))
    result = Engine(corpus).compare("avviso", list(corpus.documents), 1)
    return corpus, freeze(asdict(result), {"mode": "lexical", "top_k": 1, "depth": 1})


def test_round_trip_and_order(snapshot):
    corpus, bundle = snapshot
    obj = unpack(json.loads(json.dumps(bundle)), corpus)
    assert obj.input_hash == bundle["input_hash"]
    assert [e.evidence_id for e in obj.evidence] == [
        r["evidence_id"] for r in bundle["input"]["evidence"]
    ]
    changed = json.loads(json.dumps(bundle))
    changed["input"]["evidence"].reverse()
    with pytest.raises(ValueError, match="digest"):
        unpack(changed, corpus)


def test_rehashed_corrupt_source_rejected(snapshot):
    corpus, bundle = snapshot
    changed = json.loads(json.dumps(bundle))
    changed["input"]["evidence"][0]["quote"] += " invented"
    changed["input_hash"] = digest(changed["input"])
    with pytest.raises(ValueError, match="verification"):
        unpack(changed, corpus)


def test_remote_endpoint_requires_explicit_opt_in():
    with pytest.raises(ValueError):
        Settings("demo", "https://remote.example/v1/chat/completions")
    Settings("demo", "https://remote.example/v1/chat/completions", allow_external=True)


def test_unknown_citation_and_fabricated_value_are_isolated(snapshot):
    from navisio.extraction import audit_reply, schema

    corpus, bundle = snapshot
    e = unpack(bundle, corpus).evidence[0]
    cite = {"evidence_id": e.evidence_id, "quote": e.quote}
    p = {
        "concept": "definition",
        "interpretation": "explicit",
        "primary": cite,
        "supporting": [],
        "value": None,
        "qualifications": [],
        "missing_information": [],
    }
    reply = {
        "facts": [
            p,
            {**p, "value": "7777 GBP"},
            {**p, "primary": {**cite, "evidence_id": "absent"}},
            {**p, "pages": [999]},
        ],
        "abstentions": [],
    }
    audit = audit_reply(json.dumps(reply), {e.evidence_id: e}, schema([e.evidence_id]))
    assert len(audit["accepted"]) == 1 and len(audit["rejected"]) == 3
    assert audit["accepted"][0]["semantic_verification"] == "not_checked"


def test_unfamiliar_clause_qualification_scope_abstention_and_offsets(snapshot):
    from dataclasses import replace

    from navisio.extraction import audit_reply, schema

    e = replace(
        unpack(snapshot[1], snapshot[0]).evidence[0],
        quote="The sextant travels ashore only.",
        start=13,
    )
    cite = {"evidence_id": e.evidence_id, "quote": "travels ashore only"}
    p = {
        "concept": "territory",
        "interpretation": "explicit",
        "primary": cite,
        "supporting": [],
        "value": "ashore",
        "qualifications": [{"role": "territory", "scope": "uncertain", "source": cite}],
        "missing_information": [],
    }
    raw = {
        "facts": [
            p,
            {**p, "interpretation": "inferred"},
            {**p, "primary": {**cite, "quote": "travels worldwide"}},
        ],
        "abstentions": [
            {
                "concept": "activation",
                "reason": "requires_customer_information",
                "sources": [],
            }
        ],
    }
    result = audit_reply(json.dumps(raw), {e.evidence_id: e}, schema([e.evidence_id]))
    (fact,) = result["accepted"]
    assert fact["primary"]["start"] == e.start + e.quote.index(cite["quote"])
    assert (
        fact["qualifications"][0]["scope"] == "uncertain"
        and fact["customer_applicability"] == "unknown"
    )
    assert (
        len(result["rejected"]) == 2
        and result["abstentions"][0]["reason"] == "requires_customer_information"
    )


@pytest.mark.parametrize("failure", ["timeout", "malformed", "truncated", "empty"])
def test_replay_modes_and_provider_failures(snapshot, failure):
    from navisio.extraction import replay
    from navisio.provider import Completion

    corpus, bundle = snapshot
    frozen = unpack(bundle, corpus)

    class Mock:
        def complete(self, messages, schema, settings):
            assert (
                len(
                    {
                        p["doc_id"]
                        for p in json.loads(messages[1]["content"])["passages"]
                    }
                )
                == 1
            )
            if failure == "timeout":
                raise TimeoutError("offline")
            return Completion(
                "{}" if failure == "empty" else "incomplete",
                "length" if failure == "truncated" else "stop",
                {},
            )

    model = Mock()
    a = replay(frozen, "deterministic", model, Settings("mock"))
    b = replay(frozen, "both", model, Settings("mock"))
    assert (
        a["deterministic"] == b["deterministic"] and a["input_hash"] == b["input_hash"]
    )
    assert all(
        r["status"]
        == ("provider_error" if failure == "timeout" else "malformed_response")
        for r in b["products"]
    )
    assert all("disagreements" not in r for r in b["products"])


def test_real_cli_freeze_replay_and_no_overwrite(snapshot, tmp_path):
    from navisio.cli import main

    corpus, bundle = snapshot
    data = bundle["input"]
    result = {
        "side_by_side": data["documents"],
        "revision": corpus.revision,
        "query": {"question": data["question"]},
        "evidence": data["evidence"],
    }
    result_file = tmp_path / "result.json"
    config_file = tmp_path / "config.json"
    frozen_file = tmp_path / "frozen.json"
    output = tmp_path / "replay.json"
    result_file.write_text(json.dumps(result))
    config_file.write_text(json.dumps(data["retrieval"]))
    assert (
        main(
            [
                "freeze",
                "--result",
                str(result_file),
                "--config",
                str(config_file),
                "--out",
                str(frozen_file),
            ]
        )
        == 0
    )
    args = ["extract", "--input", str(frozen_file), "--out", str(output)]
    assert main(args) == 0
    assert json.loads(output.read_text())["input_hash"] == bundle["input_hash"]
    with pytest.raises(SystemExit):
        main(args)


def test_cross_product_and_sliced_numbers_rejected(snapshot):
    from dataclasses import replace

    from navisio.extraction import audit_reply, schema

    frozen = unpack(snapshot[1], snapshot[0])
    e, other = frozen.evidence
    e = replace(e, quote="Subject to a 1500 crown annual ceiling.")
    cite = {"evidence_id": e.evidence_id, "quote": "50"}
    p = {
        "concept": "limit",
        "interpretation": "explicit",
        "primary": cite,
        "supporting": [],
        "value": "50",
        "qualifications": [],
        "missing_information": [],
    }
    cross = {**p, "primary": {"evidence_id": other.evidence_id, "quote": other.quote}}
    reply = audit_reply(
        json.dumps({"facts": [p, cross], "abstentions": []}),
        {e.evidence_id: e},
        schema([e.evidence_id]),
    )
    assert len(reply["rejected"]) == 2 and not reply["accepted"]


def test_abstention_only_is_valid_and_ledger_scoped(snapshot):
    from navisio.extraction import replay
    from navisio.provider import Completion

    class Mock:
        def complete(self, messages, schema, settings):
            sources = json.loads(messages[1]["content"])["passages"]
            abstain = {
                "concept": "replacement_cost",
                "reason": "missing_evidence",
                "sources": [],
            }
            assert len({e["edition"] for e in sources}) == 1
            return Completion(
                json.dumps({"facts": [], "abstentions": [abstain]}), "stop", {}
            )

    result = replay(unpack(snapshot[1], snapshot[0]), "llm", Mock(), Settings("mock"))
    assert "deterministic" not in result
    assert all(
        p["valid_structured_output"] and not p["accepted"] and p["abstentions"]
        for p in result["products"]
    )
