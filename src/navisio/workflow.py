"""One comparison run, preserving separate rule facts, proposals and review findings."""

from collections import defaultdict
from dataclasses import asdict, replace
from time import perf_counter

from .assessment import validate_links
from .batched import Budget, batched_replay
from .cli import encoded, write_exports
from .engine import Engine
from .frozen import freeze, unpack
from .ollama_local import Ollama
from .ollama_pilot import probes
from .provider import OllamaProvider
from .verification import verify_claim


def report(result, facts, comparisons, checks, extraction):
    lines = [
        "# Policy comparison",
        "",
        result.query.question,
        "",
        "## Comparison findings",
        "",
    ]
    for row in comparisons:
        lines.extend(
            [
                f"### {row['section']} · {row['concept']}",
                "",
                f"Candidate outcome **{row['outcome']}** · assessment **{row['verification_status']}**",
                "",
                row["explanation"],
                "",
            ]
        )
        for side in row["products"]:
            values = ", ".join(side.get("values", [])) or "No aligned value established"
            lines.append(
                f"- {side['product']} · {values}. "
                + ", ".join(f"`{e}`" for e in side["evidence_ids"])
            )
        lines.extend(["", *row["unresolved"], ""])
    if not comparisons:
        lines.append("The retrieved facts did not establish an aligned comparison.")
    for item in result.side_by_side:
        lines.extend(["", f"## {item.insurer} · {item.product} ({item.edition})", ""])
        local = [f for f in facts if f["doc_id"] == item.doc_id]
        if not local:
            lines.append(
                "No contractual fact was established in the selected passages."
            )
        for f in local:
            v = checks[f["fact_id"]]
            lines.extend(
                [
                    f"**{f['concept']}** · {f['extraction_method']} · {v['status']}",
                    "",
                    f"{f['wording']} (`{f['governing_evidence_id']}`, article {f['article']}, pages {', '.join(map(str, f['pages']))})",
                    "",
                ]
            )
            for q in f.get("qualifications", []):
                lines.append(
                    f"- {q['role']} ({q['scope']}) · {q['source']['quote']} (`{q['source']['evidence_id']}`)"
                )
            for field in (
                "related_exclusions",
                "related_exceptions",
                "activation_conditions",
                "schedule_parameters",
                "missing_information",
            ):
                if f.get(field):
                    lines.append(
                        f"- {field.replace('_', ' ')} · " + ", ".join(f[field])
                    )
            lines.extend([v["explanation"], ""])
    lines += [
        "## Limitations",
        "",
        "Customer-specific activation requires the applicable schedule. Retrieval gaps leave coverage unresolved. Assessments are machine generated and have not undergone independent human review.",
    ]
    if extraction.get("error") or extraction.get("unprocessed"):
        lines.append(
            "Model extraction was incomplete. See the unprocessed evidence and errors in facts.json."
        )
    return "\n".join(lines) + "\n"


def analyze(
    corpus,
    question,
    documents,
    k,
    depth,
    out,
    mode="deterministic",
    verification="rules",
    settings=None,
    retriever=None,
    *,
    retrieval_options=None,
    provider=None,
):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh comparison directory")
    start = perf_counter()
    result = Engine(corpus, retriever=retriever, expansion_depth=depth).compare(
        question, documents, k
    )
    validate_links(corpus, result)
    data = asdict(result)
    retrieval = {"top_k": k, "expansion_depth": depth, **(retrieval_options or {})}
    frozen = unpack(freeze(data, retrieval), corpus)
    rules = data["contract_facts"]
    proposals = []
    extraction = {"mode": mode, "unprocessed": []}
    judge = None
    available = mode == "assisted" or verification == "ollama"
    runtime = {}
    if available and provider is None:
        provider = OllamaProvider()
        client = Ollama(settings.endpoint, settings.timeout)
        try:
            provider.identity = client.identity(settings.model)
            runtime = {
                "identity": provider.identity,
                "smoke": dict(probes(client, settings.model)),
            }
            if any(row["issue"] for row in runtime["smoke"].values()):
                raise ValueError("Ollama smoke gate failed")
        except (ValueError, OSError) as exc:
            available = False
            runtime["error"] = str(exc)
    if mode == "assisted":
        if available:
            replay = batched_replay(
                frozen, "llm", provider, settings, Budget(refine=True)
            )
            extraction["replay"] = replay
            for product in replay["products"]:
                proposals.extend(product["accepted"])
                extraction["unprocessed"].extend(product["unprocessed"])
        else:
            extraction.update(
                error=runtime["error"],
                unprocessed=[e.evidence_id for e in frozen.evidence],
            )
    if verification == "ollama" and available:

        def judge(messages, schema):
            completion = provider.complete(
                messages, schema, replace(settings, max_tokens=512)
            )
            if completion.finish_reason != "stop":
                raise ValueError(
                    f"Incomplete verifier response: {completion.finish_reason}"
                )
            return completion.content

    facts = [*rules, *proposals]
    checks = {f["fact_id"]: verify_claim(f, data["evidence"], judge) for f in facts}
    comparisons = data["comparisons"]
    by_scope = defaultdict(list)
    for f in proposals:
        by_scope[f["insurance_section"], f["concept"]].append(f)
    for (section, concept), group in by_scope.items():
        if len({f["doc_id"] for f in group}) < 2:
            continue
        sides = []
        for item in result.side_by_side:
            side = [f for f in group if f["doc_id"] == item.doc_id]
            sides.append(
                {
                    "doc_id": item.doc_id,
                    "product": item.product,
                    "fact_ids": [f["fact_id"] for f in side],
                    "values": [
                        f["normalized_value"] for f in side if f["normalized_value"]
                    ],
                    "evidence_ids": list(
                        dict.fromkeys(f["governing_evidence_id"] for f in side)
                    ),
                }
            )
        comparisons.append(
            {
                "concept": concept,
                "section": section,
                "products": sides,
                "outcome": "candidate_alignment",
                "explanation": "Model proposals share a concept and section. Asset and contractual equivalence require review.",
                "unresolved": [],
            }
        )
    for row in comparisons:
        ids = [
            i
            for s in row["products"]
            for i in [*s["fact_ids"], *s.get("qualification_fact_ids", [])]
        ]
        statuses = {checks[i]["status"] for i in ids}
        row["verification_status"] = next(
            (
                s
                for s in (
                    "contradicted",
                    "missing_qualification",
                    "insufficient_evidence",
                )
                if s in statuses
            ),
            "requires_review",
        )
        row["claim_assessments"] = {i: checks[i]["status"] for i in ids}
    verification_data = {
        "requested_method": verification,
        "human_reviewed": False,
        "claims": list(checks.values()),
        "inference_error": runtime.get("error") if verification == "ollama" else None,
    }
    data.update(
        input_hash=frozen.input_hash,
        retrieval=retrieval,
        runtime=runtime,
        extraction=extraction,
        model_proposals=proposals,
        verification=verification_data,
    )
    data["limitations"] = [
        s for s in data["limitations"] if s != "Semantic support has not been checked."
    ]
    data["limitations"].append(
        "Claim assessments are machine-generated. Customer applicability and independent accuracy remain unresolved."
    )
    data["timings"]["analysis_seconds"] = perf_counter() - start
    files = {
        "result": data,
        "evidence": {"evidence": data["evidence"], "audit": data["audit"]},
        "facts": {
            "deterministic": rules,
            "proposals": proposals,
            "extraction": extraction,
        },
        "comparisons": {
            "comparisons": comparisons,
            "relationships": data["relationships"],
        },
        "verification": verification_data,
    }
    write_exports(
        out,
        {
            **{name + ".json": encoded(obj) for name, obj in files.items()},
            "report.md": report(result, facts, comparisons, checks, extraction),
        },
    )
    return result, data
