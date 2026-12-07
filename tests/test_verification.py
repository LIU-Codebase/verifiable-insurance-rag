import json

import pytest

from navisio.verification import refined, verify_claim


def passage(key, text, heading="Copper register", **extra):
    return {
        "evidence_id": key,
        "doc_id": "guild",
        "edition": "A",
        "article": key,
        "section_heading": heading,
        "heading_path": heading,
        "quote": text,
        "related_evidence": [],
        **extra,
    }


def claim(e, **extra):
    return {
        "fact_id": "test",
        "doc_id": e["doc_id"],
        "edition": e["edition"],
        "governing_evidence_id": e["evidence_id"],
        "supporting_evidence_ids": [e["evidence_id"]],
        "insurance_section": e["section_heading"],
        "wording": e["quote"],
        "concept": "retention",
        "normalized_value": None,
        "extraction_method": "llm_proposal",
        "qualifications": [],
        "missing_information": [],
        **extra,
    }


def test_missing_quantity_and_wrong_nearby_asset():
    bell = passage("b", "Bell retention is 17 florins per voyage.")
    sail = passage("s", "Sail retention is 81 florins.")
    row = verify_claim(claim(bell), [bell, sail])
    assert (
        row["status"] == "missing_qualification"
        and "s" in row["additional_evidence_ids"]
    )
    assert (
        verify_claim(claim(bell, normalized_value="81 florins"), [bell, sail])["status"]
        == "contradicted"
    )
    assert (
        verify_claim(claim(sail, normalized_value="81 florins"), [sail])["status"]
        == "supported"
    )


def test_activation_found_outside_selected_evidence_and_product_isolation():
    base = passage("g", "Service charges are reimbursed.", "Orchid charter")
    gate = passage(
        "q", "Orchid charter applies only if the seal is countersigned.", "Membership"
    )
    foreign = passage("z", "All members qualify.", doc_id="other")
    r = verify_claim(claim(base), [base, gate, foreign])
    assert (
        r["additional_evidence_ids"] == ["q"] and r["status"] == "missing_qualification"
    )
    assert "activation" in str(r["missing_qualifications"])


@pytest.mark.parametrize(
    "text,role",
    [
        ("Excluded unless packed in felt.", "exception"),
        ("Applies in the island district only.", "territory"),
        ("Report after discovery.", "time"),
    ],
)
def test_material_roles(text, role):
    e = passage("a", text)
    assert role in str(verify_claim(claim(e), [e])["missing_qualifications"])


def test_separate_judgment_requires_citations_and_cannot_clear_known_gate():
    e = passage("q", "Charges payable only when the election is signed.")

    def verdict(messages, schema):
        assert json.loads(messages[1]["content"])["passages"][0]["quote"] == e["quote"]
        return json.dumps(
            {
                "status": "supported",
                "evidence_ids": ["q"],
                "explanation": "reviewed",
                "missing_qualifications": [],
            }
        )

    r = verify_claim(claim(e), [e], verdict)
    assert (
        r["disagreement"]
        and r["status"] == "missing_qualification"
        and not r["human_reviewed"]
    )
    r = verify_claim(
        claim(e), [e], lambda *a: verdict(*a).replace('["q"]', '["alien"]')
    )
    assert "verification_error" in r and r["status"] == "missing_qualification"


def test_refinement_preserves_input_passages_and_span_selection():
    original = [
        {"role": "system", "content": "Select span IDs."},
        {"role": "user", "content": "frozen"},
    ]
    changed = refined(original)
    assert changed[1] == original[1] and original[0]["content"] == "Select span IDs."
    assert "requires_customer_information" in changed[0]["content"]


def test_independent_parent_article_schedule_and_negative_wording():
    main = passage("m", "The fifteen days are extended to 30 days.", article="3.7.2")
    gate = passage(
        "g", "Art. 3.7 applies only if expressly selected in the signed schedule."
    )
    row = verify_claim(claim(main, normalized_value="30 days"), [main, gate])
    assert "Check activation in g" in row["missing_qualifications"]
    denied = passage("x", "Moonstones are not covered.")
    assert (
        verify_claim(claim(denied, concept="covered"), [denied])["status"]
        == "contradicted"
    )


def test_repetition_guard_preserves_indented_json():
    from navisio.ollama_pilot import generation_issue

    row = {"finish_reason": "stop", "response": '{\n            "value": null\n}'}
    assert generation_issue(row) is None
    assert generation_issue({**row, "response": "!" * 200})


def test_navigation_match_does_not_transfer_election_to_another_loss():
    base = passage(
        "r", "Cable repair costs 52 guilders.", heading_path="Works > Beacon lamp"
    )
    gate = passage(
        "g", "Beacon lamp cover applies only if elected on the signed schedule."
    )
    row = verify_claim(claim(base, normalized_value="52 guilders"), [base, gate])
    assert not row["missing_qualifications"]
    assert (
        row["status"] == "requires_review"
        and "heading match only" in row["explanation"]
    )


def test_product_dependency_and_customer_election_are_separate():
    e = passage("p", "The plate excess is specified in the personal schedule.")
    q = {
        "source": {**e, "section": e["section_heading"]},
        "role": "dependency",
        "scope": "stated",
    }
    f = claim(
        e,
        concept="plate_excess",
        customer_applicability="unknown",
        missing_information=["requires_customer_information"],
        qualifications=[q],
    )

    def judge(messages, schema):
        assertion = json.loads(messages[1]["content"])["claim"]
        assert assertion["normalized_value"] is None and "primary" not in assertion
        assert (
            "wording" not in assertion
            and assertion["qualifications"][0]["role"] == "dependency"
        )
        return json.dumps(
            {
                "status": "supported",
                "explanation": "The wording specifies the source of the amount.",
                "missing_qualifications": [],
                "evidence_ids": ["p"],
            }
        )

    assert verify_claim(f, [e], judge)["status"] == "supported"
    assert (
        verify_claim({**f, "customer_applicability": "active"}, [e], judge)["status"]
        == "insufficient_evidence"
    )
    assert (
        verify_claim({**f, "qualifications": []}, [e])["status"]
        == "missing_qualification"
    )


def test_revised_deadline_value_and_election_bind_to_correct_spans():
    from test_comparison import ev

    from navisio.batched import paragraphs, parse_batch, request

    main = ev(
        "g",
        "8.3",
        "Gauge dispatch",
        "Gauge dispatch replaces 6 weeks with 13 weeks.",
        "Freight",
    )
    gate = ev(
        "g",
        "8",
        "Election",
        "Art. 8 operates only if elected on the signed schedule.",
        "Freight",
    )
    lens = ev("g", "9", "Lens excess", "Lens excess is 27 ducats per crate.", "Freight")
    target = paragraphs(main, 1)
    ctx = paragraphs(gate, 2) + paragraphs(lens, 3)
    _, schema = request("Compare dispatch terms.", target, ctx)
    proposal = {
        "concept": "gauge_dispatch_deadline",
        "value": "13 weeks",
        "primary": target[0].key,
        "missing_information": ["requires_customer_information"],
        "qualifications": [
            {"role": "exception", "scope": "stated", "span": target[0].key},
            {"role": "activation", "scope": "stated", "span": ctx[0].key},
        ],
    }

    def extract(value):
        return parse_batch(
            json.dumps({"facts": [{**proposal, "value": value}], "abstentions": []}),
            schema,
            target,
            ctx,
        )

    (f,), _, rejected = extract("13 weeks")
    assert not rejected and f["normalized_value"] == "13 weeks"
    assert f["customer_applicability"] == "unknown"
    assert {q["source"]["evidence_id"] for q in f["qualifications"]} == {
        main.evidence_id,
        gate.evidence_id,
    }
    assert extract("27 ducats")[2] and extract("6 to 13 weeks")[2]


def test_distinct_asset_deductibles_remain_bound_to_their_own_wording():
    from test_comparison import ev

    from navisio.batched import paragraphs, parse_batch, request

    wax = ev(
        "g", "3", "Wax seals", "Wax seal deductible is 9 obols per packet.", "Transit"
    )
    tiles = ev(
        "g", "4", "Clay tiles", "Clay tile deductible is 62 obols per chest.", "Transit"
    )
    target = paragraphs(wax, 1) + paragraphs(tiles, 2)
    _, schema = request("Compare deductibles.", target, [])
    facts = [
        {
            "concept": concept,
            "value": value,
            "primary": span.key,
            "missing_information": [],
            "qualifications": [
                {"role": "unit_or_basis", "scope": "stated", "span": span.key}
            ],
        }
        for concept, value, span in zip(
            ("wax_seal_deductible", "clay_tile_deductible"),
            ("9 obols", "62 obols"),
            target,
            strict=True,
        )
    ]

    def bind():
        return parse_batch(
            json.dumps({"facts": facts, "abstentions": []}), schema, target, []
        )

    accepted, _, rejected = bind()
    assert not rejected
    assert [(f["normalized_value"], f["governing_evidence_id"]) for f in accepted] == [
        ("9 obols", wax.evidence_id),
        ("62 obols", tiles.evidence_id),
    ]
    facts[0]["value"] = "62 obols"
    accepted, _, rejected = bind()
    assert len(accepted) == 1 and rejected[0]["index"] == 0


def test_unqualified_election_cannot_be_promoted_by_model_support():
    target = passage("t", "The kiln inspection period is 18 weeks.", article="7.4.2")
    gate = passage(
        "g", "Art. 7.4 applies only if expressly selected in the signed schedule."
    )

    def assess(assertion):
        f = claim(target, claim=assertion, extraction_method="verifier_fixture")
        raw = json.dumps(
            {
                "status": "supported",
                "evidence_ids": ["t"],
                "explanation": "The period appears in the source.",
                "missing_qualifications": [],
            }
        )
        row = verify_claim(f, [target, gate], lambda *_: raw)
        assert (
            row["model_verdict"]["status"] == "supported" and row["raw_verdict"] == raw
        )
        return row

    assert assess(target["quote"])["status"] == "missing_qualification"
    assert (
        assess("This customer's inspection period is 18 weeks.")["status"]
        == "insufficient_evidence"
    )
    assert assess("The period is 18 weeks if available.")["status"] == "requires_review"
    assert assess(target["quote"] + " " + gate["quote"])["status"] == "supported"


def test_heading_only_model_objection_is_unresolved():
    target = passage(
        "w",
        "Winch repair pays 14 marks per breakdown.",
        heading_path="Pier ledger > Beacon lamp",
    )
    lamp = passage("l", "Beacon lamp repairs require a countersigned card.")
    f = claim(target, claim=target["quote"], extraction_method="verifier_fixture")
    raw = json.dumps(
        {
            "status": "missing_qualification",
            "evidence_ids": ["w", "l"],
            "explanation": "An election is missing.",
            "missing_qualifications": ["counter-signature"],
        }
    )
    row = verify_claim(f, [target, lamp], lambda *_: raw)
    assert row["status"] == "requires_review" and not row["missing_qualifications"]
    assert row["model_verdict"]["missing_qualifications"] == ["counter-signature"]


def test_recorded_scope_pilot_combined_decisions(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    journal = root / "outputs/mvp/scope-rerun-journal.json"
    if not journal.exists():
        pytest.skip("recorded T4 journal unavailable")
    dest = tmp_path / "replay"
    subprocess.run(
        [
            sys.executable,
            "experiments/colab/checkpoint_b.py",
            "import-ollama",
            str(journal),
            "--out",
            str(dest),
        ],
        cwd=root,
        check=True,
    )
    data = json.loads((dest / "verification_results.json").read_text())
    saved = json.loads(journal.read_text())
    for key, row in data["verifier_only_challenges"].items():
        assert row["raw_verdict"] == saved["fixture_calls"][key]["response"]
        assert "verification_error" not in row
    for row in data["extracted_claims"]:
        assert row["raw_verdict"] == saved["verifier_calls"][row["fact_id"]]["response"]
    cases = data["verifier_only_challenges"]
    assert cases["v01"]["model_verdict"]["status"] == "supported"
    assert cases["v01"]["status"] == "missing_qualification"
    assert cases["v02"]["status"] == "insufficient_evidence"
    assert (
        cases["v04"]["status"] == "requires_review"
        and not cases["v04"]["missing_qualifications"]
    )
    towing = next(r for r in data["extracted_claims"] if r["claim"]["article"] == "H")
    assert towing["missing_qualifications"] == ["Check territory in harbour/c1@0-88"]


def test_uncertain_attachment_does_not_establish_election():
    e = passage("p", "Repair is payable only if elected on the signed schedule.")
    proposal = claim(
        e,
        customer_applicability="unknown",
        missing_information=["requires_customer_information"],
        qualifications=[
            {
                "role": "activation",
                "scope": "uncertain",
                "source": {**e, "section": e["section_heading"]},
            }
        ],
    )
    raw = json.dumps(
        {
            "status": "supported",
            "missing_qualifications": [],
            "explanation": "Applies.",
            "evidence_ids": ["p"],
        }
    )
    r = verify_claim(proposal, [e], lambda *_: raw)
    assert (
        r["status"] == "missing_qualification"
        and r["model_verdict"]["status"] == "supported"
    )
