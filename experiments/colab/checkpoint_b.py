"""Export the five frozen pilot cases and replay returned generations locally."""

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from navisio import ollama_pilot
from navisio.adapter import load_registry
from navisio.batched import (
    CORRECTION,
    Budget,
    cost,
    parse_batch,
    provision_groups,
    request,
)
from navisio.extraction import check_shape, disagreements, unique_keys
from navisio.facts import extract_facts
from navisio.frozen import digest, save_new, unpack
from navisio.ollama_local import MODEL, MODEL_DIGEST, options
from navisio.pilot_challenges import challenges
from navisio.verification import refined, verify_claim

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
CPU = ROOT / "outputs/phase3b/cpu"
REAL = "BIZ-DEV-04"
CASES = ("harbour", "glasshouse", "archive", "observatory", REAL)
CONFIG = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    "quantization": "bnb-nf4-double-fp16",
    "context_tokens": 8192,
    "max_new_tokens": 768,
    "do_sample": False,
    "num_beams": 1,
    "seed": 0,
    "schema_mode": "system_prompt",
}
ZIP = HOME / "checkpoint_b_input.zip"


def read(path):
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_keys)


def prepare():
    synthetic = load_registry(CPU / "synthetic/data/registry.json")
    policies = load_registry(ROOT / "data/document_registry.json")
    cases, indexes = {}, {}
    for key in CASES:
        bundle = read(CPU / key / "input.json")
        frozen = unpack(bundle, policies if key == REAL else synthetic)
        jobs, spans = [], {}
        for did in frozen.documents:
            for ev, _, groups in provision_groups(
                frozen, did, Budget(), CONFIG["max_new_tokens"]
            ):
                for target, context, omitted in groups:
                    if (
                        cost(frozen.question, target, context)
                        + CONFIG["max_new_tokens"]
                        > CONFIG["context_tokens"]
                    ):
                        raise ValueError(
                            f"Oversized intact provision: {ev.evidence_id}"
                        )
                    messages, schema = request(frozen.question, target, context)
                    job = {
                        "doc_id": did,
                        "evidence_id": ev.evidence_id,
                        "messages": messages,
                        "schema": schema,
                        "omitted_context": omitted,
                    }
                    schema_prompt = (
                        "\nReturn only JSON matching this schema:\n"
                        + json.dumps(
                            schema,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    )
                    job["system_prompts"] = [
                        messages[0]["content"] + extra + schema_prompt
                        for extra in ("", "\n" + CORRECTION)
                    ]
                    job["span_map"] = {
                        span.key: [
                            span.evidence.evidence_id,
                            span.evidence.start + span.start,
                            span.evidence.start + span.end,
                        ]
                        for span in [*target, *context]
                    }
                    jid = digest([key, frozen.input_hash, job])
                    jobs.append({"id": jid, **job})
                    spans[jid] = (target, context)
        cases[key] = {"frozen": bundle, "jobs": jobs}
        indexes[key] = (frozen, spans)
    manifest = {
        "version": 1,
        "config": CONFIG,
        "correction": CORRECTION,
        "cases": cases,
    }
    return manifest, indexes


def export(path, manifest):
    info = ZipInfo("experiment.json")
    data = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()
    with ZipFile(path, "w") as archive:
        archive.writestr(info, data, compress_type=ZIP_DEFLATED)


def previous(key, input_hash):
    prior = read(
        ROOT / "outputs/checkpoint-a/bounded.json"
        if key == REAL
        else CPU / key / "extraction.json"
    )
    if prior["input_hash"] != input_hash:
        raise ValueError(f"Different baseline input for {key}")
    rows = prior["products"]
    if key == REAL:
        calls = [a for row in rows for b in row["batches"] for a in b["attempts"]]
        valid = sum(a["status"] in {"audited", "invalid_proposal"} for a in calls)
        seconds = sum(a["seconds"] for a in calls)
    else:
        calls = [p for p in rows if "request_hash" in p]
        valid = sum(p.get("valid_structured_output", False) for p in calls)
        seconds = sum(p["inference_seconds"] for p in calls)
    rejected = Counter(
        r["reason"]
        for a in calls
        for r in a.get("rejected", [])
        if r.get("group", "facts") == "facts"
    )
    return {
        "protocol": "bounded" if key == REAL else "whole_product",
        "calls": len(calls),
        "valid": valid,
        "seconds": seconds,
        "rejected": dict(rejected),
        "accepted": [f for p in rows for f in p.get("accepted", [])],
        "abstentions": [a for p in rows for a in p.get("abstentions", [])],
    }


def audit(
    manifest,
    indexes,
    journal,
    selected=None,
    revision=CONFIG["revision"],
    response_issue=None,
):
    if (
        journal["package_hash"] != digest(manifest)
        or journal["config"] != CONFIG
        or not isinstance(journal["attempts"], dict)
    ):
        raise ValueError("Unexpected package hash, configuration or journal format")
    cases, pending, consumed = {}, [], set()
    for key, case in manifest["cases"].items():
        jobs = [
            job for job in case["jobs"] if selected is None or job["id"] in selected
        ]
        if not jobs:
            continue
        frozen, spans = indexes[key]
        start = perf_counter()
        deterministic = [asdict(f) for f in extract_facts(list(frozen.evidence))]
        elapsed = perf_counter() - start
        if selected is not None:
            governing = {job["evidence_id"] for job in jobs}
            deterministic = [
                f for f in deterministic if f["governing_evidence_id"] in governing
            ]
        accepted, abstained, attempts, unresolved = {}, {}, [], []
        for job in jobs:
            jid = job["id"]
            resolved = False
            for number in range(2):
                aid = f"{jid}.{number}"
                if aid not in journal["attempts"]:
                    pending.append(aid)
                    break
                record = journal["attempts"][aid]
                if (
                    record["input_hash"] != frozen.input_hash
                    or record["case"] != key
                    or not math.isfinite(record["seconds"])
                    or record["seconds"] < 0
                ):
                    raise ValueError(f"Incorrect case, hash or timing on {aid}")
                actual_messages = [
                    {"role": "system", "content": job["system_prompts"][number]},
                    job["messages"][1],
                ]
                if journal.get("extraction_revision") in (2, 3):
                    actual_messages = refined(
                        actual_messages, journal["extraction_revision"]
                    )
                session = record["session"]
                if (
                    record["prompt_hash"] != digest(actual_messages)
                    or type(session) is not int
                    or not 0 <= session < len(journal["runtime"])
                    or journal["runtime"][session].get("revision") != revision
                ):
                    raise ValueError(f"Incorrect prompt hash or model session on {aid}")
                consumed.add(aid)
                row = {**record, "id": aid}
                attempts.append(row)
                row.update(
                    json_valid=False,
                    schema_valid=False,
                    information_sufficiency="unassessed",
                )
                try:
                    parsed = json.loads(
                        record.get("response", ""), object_pairs_hook=unique_keys
                    )
                    row["json_valid"] = True
                    check_shape(parsed, job["schema"])
                    row["schema_valid"] = True
                except (ValueError, RecursionError):
                    pass
                if record["finish_reason"] == "error":
                    row["status"] = "runtime_error"
                    break
                try:
                    if response_issue and (issue := response_issue(record)):
                        raise ValueError(issue)
                    if record["finish_reason"] != "stop":
                        raise ValueError(
                            "Incomplete generation: " + record["finish_reason"]
                        )
                    facts, abstentions, rejects = parse_batch(
                        record["response"], job["schema"], *spans[jid]
                    )
                    row["accepted_fact_ids"] = [f["fact_id"] for f in facts]
                    accepted.update((f["fact_id"], f) for f in facts)
                    abstained.update((digest(a), a) for a in abstentions)
                    proposals = json.loads(record["response"])["facts"]
                    row["rejected"] = [
                        {**r, "proposal": proposals[r["index"]]} for r in rejects
                    ]
                    row["status"] = "valid"
                    if not rejects:
                        resolved = True
                        break
                except (ValueError, RecursionError) as exc:
                    row.update(status="invalid_response", reason=str(exc))
            if not resolved:
                unresolved.append(jid)
        facts = list(accepted.values())
        deferred = {
            job["evidence_id"] for job in case["jobs"] if job["id"] in unresolved
        }
        cases[key] = {
            "input_hash": frozen.input_hash,
            "deterministic": deterministic,
            "deterministic_seconds": elapsed,
            "previous": previous(key, frozen.input_hash),
            "attempts": attempts,
            "accepted": facts,
            "abstentions": list(abstained.values()),
            "disagreements": disagreements(
                [
                    f
                    for f in deterministic
                    if f["governing_evidence_id"] not in deferred
                ],
                [f for f in facts if f["governing_evidence_id"] not in deferred],
            ),
            "unresolved": unresolved,
        }
    if consumed != journal["attempts"].keys():
        raise ValueError("Unknown attempt or unsolicited corrective response")
    return cases, pending


def report(cases):
    lines = [
        "# Controlled extraction pilot",
        "",
        "| Case | Extractor | Valid / calls | Facts | Fact rejections | Abstentions | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    reasons = Counter()
    for key, c in cases.items():
        p = c["previous"]

        def line(method, valid, facts, rejects, abstain, seconds, key=key):
            lines.append(
                f"| {key} | {method} | {valid} | {facts} | {rejects} | {abstain} | {seconds} |"
            )

        line(
            "Deterministic",
            "n/a",
            len(c["deterministic"]),
            "n/a",
            "n/a",
            f"{c['deterministic_seconds']:.4f}",
        )
        line(
            "0.5B " + p["protocol"],
            f"{p['valid']}/{p['calls']}",
            len(p["accepted"]),
            sum(p["rejected"].values()),
            len(p["abstentions"]),
            f"{p['seconds']:.2f}",
        )
        reasons.update({("0.5B", k): v for k, v in p["rejected"].items()})
        calls = c["attempts"]
        rejected = [r for a in calls for r in a.get("rejected", [])]
        reasons.update(("7B", r["reason"]) for r in rejected)
        if calls:
            n = sum(a["status"] == "valid" for a in calls)
            line(
                f"7B ({len(c['unresolved'])} unresolved batches)",
                f"{n}/{len(calls)}",
                len(c["accepted"]),
                len(rejected),
                len(c["abstentions"]),
                f"{sum(a['seconds'] for a in calls):.2f}",
            )
        else:
            line("7B", "pending", "—", "—", "—", "—")
    lines += ["", "Fact rejection reasons across attempts", ""]
    lines.extend(f"- {m}: {n} × {reason}" for (m, reason), n in reasons.items())
    lines += [
        "",
        "Counts use structurally accepted facts and abstentions. Invalid whole replies are recorded separately in the audit. Synthetic CPU runs used whole-product requests; the real CPU pair used bounded requests with constrained decoding. GPU decoding requests JSON through the prompt. CPU times use prior provider timings; GPU times cover templating and generation, including device synchronization on token readback. Model loading is recorded separately.",
        "",
        "Independent interpretation review is pending for all three extractors. Correct interpretations, missing material qualifications, incorrect clause/property associations and unsupported claims are unscored. Review instructions are in experiments/colab/README.md.",
    ]
    return "\n".join(lines) + "\n"


def import_pilot(manifest, indexes, journal, directory):
    """Audit the diagnostic run without scheduling any further requests."""
    if (
        journal.get("protocol") != "diagnostic_pilot_v1"
        or journal["package_hash"] != digest(manifest)
        or journal["config"] != CONFIG
        or len(journal["runtime"]) != 1
    ):
        raise ValueError("Unexpected diagnostic protocol or frozen input")
    runtime = journal["runtime"][0]
    profile = runtime["profile"]
    if profile not in {"baseline", "nf4_compute_fp32", "dense_control"}:
        raise ValueError("Unknown diagnostic profile")
    jobs = manifest["cases"]
    selected = [j["id"] for key in ("harbour", "archive") for j in jobs[key]["jobs"]]
    selected.extend(
        j["id"] for j in jobs[REAL]["jobs"] if "clause_1.11.5_" in j["evidence_id"]
    )
    if len(selected) != 5:
        raise ValueError("Unexpected pilot selection")
    smoke = journal["smoke"]
    passed = (
        journal["gate"] == "passed"
        and set(smoke) == {"english", "italian", "json", "clause"}
        and all(
            r["passed"] and r["logits_finite"] and r["finish_reason"] == "stop"
            for r in smoke.values()
        )
    )
    attempts = journal["attempts"]
    if list(attempts) != [jid + ".0" for jid in selected[: len(attempts)]]:
        raise ValueError("Unexpected pilot attempt or sequence")
    if attempts and (
        not passed
        or profile == "dense_control"
        or runtime["model"] != CONFIG["model"]
        or runtime["compute_dtype"]
        != ("float16" if profile == "baseline" else "float32")
    ):
        raise ValueError(
            "Pilot requires a passing smoke gate on the recorded 7B configuration"
        )
    cases, _ = audit(manifest, indexes, journal, selected=set(selected))
    lines = [
        "# Diagnostic pilot",
        "",
        (
            f"Profile `{profile}`. Smoke gate `{journal['gate']}`. "
            f"{len(attempts)} of 5 authorized extraction calls recorded."
        ),
        "",
        "| Probe | Passed | Finite logits | Finish | Tokens in / out | Longest run | Seconds |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for name, r in smoke.items():
        lines.append(
            f"| {name} | {r['passed']} | {r['logits_finite']} | {r['finish_reason']} | "
            f"{r['prompt_tokens']} / {r['output_tokens']} | {r['repetition']['longest_run']} | {r['seconds']:.3f} |"
        )
    lines += [
        "",
        "| Case | Valid / recorded | Accepted facts | Rejected proposals | Abstentions |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, c in cases.items():
        calls = c["attempts"]
        if calls:
            lines.append(
                f"| {key} | {sum(a['status'] == 'valid' for a in calls)}/{len(calls)} | "
                f"{len(c['accepted'])} | {sum(len(a.get('rejected', [])) for a in calls)} | {len(c['abstentions'])} |"
            )
    lines += [
        "",
        (
            "Review accepted wording and qualifications against the governing evidence in audit.json. "
            "Check Harbour's election, Archive's property and schedule, and the Allianz endorsement gate. "
            "A valid abstention or schema match alone does not establish interpretive success. Further extraction requires review."
        ),
    ]
    if journal.get("error") or runtime.get("setup_error"):
        lines += ["", str(journal.get("error") or runtime["setup_error"])]
    directory.mkdir(parents=True, exist_ok=False)
    save_new(
        directory / "audit.json",
        {**journal, "cases": cases, "semantic_verification": "not_checked"},
    )
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    print(directory, f"{len(attempts)} pilot calls; smoke gate {journal['gate']}")


def bundle_runner(path):
    files = {
        "__main__.py": b"from navisio.ollama_pilot import main\nraise SystemExit(main())\n",
        "navisio/__init__.py": b"",
    }
    # Portable validators and their local terminology resource. No corpus or labels.
    for source in sorted((ROOT / "src/navisio").iterdir()):
        if source.suffix in {".py", ".json"} and source.name != "__init__.py":
            files["navisio/" + source.name] = source.read_bytes()
    with ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)


def replay_review(fact, evidence, calls, revision):
    def recorded(messages, schema):
        verdict = calls.get(fact["fact_id"])
        if verdict is None:
            raise ValueError("No recorded verifier response")
        if (
            verdict["prompt_hash"] != digest(messages)
            or verdict["schema_hash"] != digest(schema)
            or verdict["options"] != options(512)
        ):
            raise ValueError("Verifier request mismatch")
        if problem := ollama_pilot.generation_issue(verdict):
            raise ValueError(problem)
        return verdict["response"]

    return verify_claim(fact, evidence, recorded, revision=revision)


def import_ollama(manifest, indexes, journal, directory):
    if (
        journal.get("protocol") != ollama_pilot.PROTOCOL
        or journal["package_hash"] != digest(manifest)
        or journal.get("frozen_package_config", journal["config"]) != CONFIG
        or journal.get("extraction_revision", 1) not in (1, 2, 3)
    ):
        raise ValueError("Unexpected Ollama protocol, configuration or package")
    runtime = journal["runtime"]
    if len(runtime) > 1 or (not runtime and (journal["attempts"] or journal["smoke"])):
        raise ValueError("Invalid Ollama runtime ledger")
    revision = None
    if runtime:
        run = runtime[0]
        if journal.get("extraction_revision") in (2, 3) and journal["config"] != {
            "backend": "ollama",
            "model": run["model"],
            "schema_mode": "native_json_schema",
            "generation_options": options(CONFIG["max_new_tokens"]),
        }:
            raise ValueError("Incorrect effective extraction configuration")
        revision = run["digest"]
        if (
            len(revision) != 64
            or any(c not in "0123456789abcdef" for c in revision)
            or run["revision"] != revision
            or run["details"]["format"] != "gguf"
            or (
                run["model"] == MODEL
                and (
                    revision != MODEL_DIGEST
                    or run["details"]["quantization_level"] != "Q4_K_M"
                )
            )
        ):
            raise ValueError("Unexpected GGUF identity")
    smoke = journal["smoke"]
    smoke_revision = journal.get("smoke_revision", 1)
    if type(smoke_revision) is not int or smoke_revision not in {1, 2}:
        raise ValueError("Unknown smoke revision")
    for name, row in smoke.items():
        prompt, schema = ollama_pilot.PROBES[name]
        prompt_hash = digest([{"role": "user", "content": prompt}])
        schema_hash = digest(schema)
        issue = ollama_pilot.smoke_issue(name, row)
        if smoke_revision == 1 and name == "activation":
            # Historical runner used the same reference answer with a single error message.
            prompt_hash = (
                "4749f84800a1617e44c0a0716ceab3b91be8fc1ab53c12c8b2ed06642499aa2a"
            )
            schema_hash = (
                "c9ded3b79770c6c183b67da6ada75829fdcffd994bcc306966a63ff202a7ed54"
            )
            if issue and not ollama_pilot.generation_issue(row):
                try:
                    ollama_pilot.parse_object(row["response"])
                except ValueError:
                    pass  # Both revisions retained the JSON parser error verbatim.
                else:
                    issue = "Incorrect schema, answer, activation scope or governing reference"
        if (
            row["prompt_hash"] != prompt_hash
            or row["schema_hash"] != schema_hash
            or row["options"] != options(96)
            or row["issue"] != issue
        ):
            raise ValueError("Smoke check or prompt mismatch")
    passed = set(smoke) == set(ollama_pilot.PROBES) and all(
        r["issue"] is None for r in smoke.values()
    )
    if (journal["gate"] == "passed" and not passed) or (
        journal["attempts"] and not (passed and journal["gate"] == "passed")
    ):
        raise ValueError("Extraction requires the passing Ollama smoke gate")
    jobs = {j["id"] + ".0": j for _, j in ollama_pilot.pilot_jobs(manifest)}
    for aid, row in journal["attempts"].items():
        if (
            aid not in jobs
            or row["schema_hash"] != digest(jobs[aid]["schema"])
            or row["options"] != options(CONFIG["max_new_tokens"])
        ):
            raise ValueError(
                "Unexpected pilot request, generation settings or output schema"
            )
    cases, _ = audit(
        manifest,
        indexes,
        {**journal, "config": CONFIG},
        selected={j["id"] for j in jobs.values()},
        revision=revision,
        response_issue=ollama_pilot.generation_issue,
    )
    reviews = {}
    for key, data in cases.items():
        evidence = manifest["cases"][key]["frozen"]["input"]["evidence"]
        for fact in data["accepted"]:
            fid = fact["fact_id"]

            reviews[fid] = (
                replay_review(
                    fact,
                    evidence,
                    journal.get("verifier_calls", {}),
                    journal["extraction_revision"],
                )
                if journal.get("extraction_revision") in (2, 3)
                else verify_claim(fact, evidence)
            )
        for call in data["attempts"]:
            ids = {
                e.evidence.evidence_id
                for e in indexes[key][1][call["id"].split(".")[0]][0]
            }
            checked = [
                reviews[f["fact_id"]]
                for f in data["accepted"]
                if f["governing_evidence_id"] in ids
            ]
            if checked:
                call["information_sufficiency"] = (
                    "material_gap_flagged"
                    if any(
                        r["status"]
                        in {"missing_qualification", "insufficient_evidence"}
                        for r in checked
                    )
                    else "requires_review"
                )
            elif call["status"] == "valid":
                call["information_sufficiency"] = "no_accepted_fact"
    if set(journal.get("verifier_calls", {})) - reviews.keys():
        raise ValueError("Verifier response for unknown claim")
    lines = [
        "# Ollama extraction pilot",
        "",
        f"Smoke gate: {journal['gate']}.",
        "",
        "| Probe | Outcome | Seconds |",
        "|---|---|---:|",
    ]
    if runtime:
        run = runtime[0]
        lines[2:2] = [
            f"Ollama {run['version']} · {run['model']} · {run['details']['quantization_level']} · `{revision}`",
            "",
        ]
    for name, row in smoke.items():
        lines.append(f"| {name} | {row['issue'] or 'passed'} | {row['seconds']:.2f} |")
    lines += [
        "",
        "| Case | Evidence | Validation | Rejected facts | Seconds |",
        "|---|---|---|---:|---:|",
    ]
    failures = 0
    count = 0
    summaries = []
    for case, data in cases.items():
        for call in data["attempts"]:
            count += 1
            status = call["status"]
            rejects = len(call.get("rejected", []))
            failures += int(status != "valid" or rejects > 0)
            if rejects:
                status = "valid JSON, rejected proposals"
            lines.append(
                f"| {case} | {jobs[call['id']]['evidence_id']} | {status} | {rejects} | {call['seconds']:.2f} |"
            )
        if data["attempts"]:
            summaries.append(
                f"{case}: {len(data['accepted'])} distinct structurally accepted facts; {len(data['abstentions'])} abstentions."
            )
    lines.extend(["", *summaries, "", "## Claim review", ""])
    for case, data in cases.items():
        for f in data["accepted"]:
            verdict = reviews[f["fact_id"]]
            lines.append(
                f"- {case} · {f['concept']} · {verdict['status']} · {verdict['explanation']} (`{f['governing_evidence_id']}`)"
            )

    lines += [
        "",
        f"Attempted {count}/{len(jobs)}. Structural or execution failures: {failures}/{count}."
        if count
        else "No pilot calls attempted. Failure rate unavailable.",
        "",
        "Contractual correctness is unreviewed. Review the accepted facts and abstentions in audit.json against Harbour’s election, Archive’s asset-specific schedule and Allianz’s endorsement gate. Record missed conditions or incorrect associations separately from generation and schema failures.",
    ]
    if journal.get("error"):
        lines += ["", journal["error"]]
    if not journal.get("identity_rechecked"):
        lines += ["", "End-of-run model identity was not confirmed; run is incomplete."]
    if journal.get("final_protocol") is not None:
        if journal["final_protocol"] != 1 or journal.get("extraction_revision") not in (
            2,
            3,
        ):
            raise ValueError("Unexpected final pilot revision")
        fixture_calls = journal["fixture_calls"]
        if (journal["attempts"] or fixture_calls) and (
            not runtime
            or runtime[0]["model"] != MODEL
            or "T4" not in journal.get("gpu", "")
            or not any(
                r.get("digest") == MODEL_DIGEST and r.get("size_vram", 0) > 0
                for r in journal.get("residency", [])
            )
        ):
            raise ValueError("Final pilot requires pinned GGUF residency on T4")
        if fixture_calls and (not passed or journal["attempts"].keys() != jobs.keys()):
            raise ValueError("Fixture calls require the completed extraction sequence")
        fixture_reviews = {}
        for fact, evidence in challenges(manifest):
            fixture_reviews[fact["fact_id"]] = {
                "claim": fact,
                **replay_review(
                    fact, evidence, fixture_calls, journal["extraction_revision"]
                ),
            }
        if fixture_calls.keys() - fixture_reviews.keys():
            raise ValueError("Unknown verifier fixture")
    directory.mkdir(parents=True, exist_ok=False)
    save_new(
        directory / "audit.json",
        {
            **journal,
            "frozen_package_config": CONFIG,
            "config": {
                "backend": "ollama",
                "runtime": runtime,
                "schema_mode": "native_json_schema",
                "extraction_revision": journal.get("extraction_revision", 1),
                "generation_options": options(CONFIG["max_new_tokens"]),
            },
            "cases": cases,
            "verification": reviews,
            "human_reviewed": False,
        },
    )
    if journal.get("final_protocol") == 1:
        final_artifacts(directory, journal, cases, reviews, fixture_reviews, lines)
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    print(
        directory,
        f"{count}/{len(jobs)} pilot calls; {failures} structural or execution failures",
    )


def final_artifacts(directory, journal, cases, reviews, fixtures, lines):
    # These provisional expectations are local evaluation data only.
    expected = {
        "v01": "missing_qualification",
        "v02": "insufficient_evidence",
        "v03": "contradicted",
        "v04": "supported",
        "v05": "insufficient_evidence",
    }
    extracted = {k: v for k, v in cases.items() if k in {"harbour", "archive", REAL}}
    facts = [fact for case in extracted.values() for fact in case["accepted"]]
    attempts = [a for case in extracted.values() for a in case["attempts"]]
    checks = {}
    lines.extend(
        [
            "",
            "## Verifier-only challenges",
            "",
            "| Claim | Provisional expectation | Model | Combined decision |",
            "|---|---|---|---|",
        ]
    )
    for key, row in fixtures.items():
        status = row.get("model_verdict", {}).get("status")
        checks[key] = {
            "expected": expected[key],
            "model_status": status,
            "matches_provisional_status": status == expected[key] if status else None,
        }
        lines.append(
            f"| {row['claim']['claim']} | {expected[key]} | {status or 'unassessed'} | {row['status']} |"
        )
    metrics = {
        "planned_requests": 5,
        "attempted": len(attempts),
        "normal_stops": sum(a["finish_reason"] == "stop" for a in attempts),
        "schema_valid": sum(a["schema_valid"] for a in attempts),
        "requests_yielding_facts": sum(
            bool(a.get("accepted_fact_ids")) for a in attempts
        ),
        "distinct_accepted_facts": len(facts),
        "rejected_proposals": sum(len(a.get("rejected", [])) for a in attempts),
        "abstentions": sum(len(c["abstentions"]) for c in extracted.values()),
        "extraction_seconds": sum(a["seconds"] for a in attempts),
        "claim_verifier_calls": len(journal["verifier_calls"]),
        "fixture_verifier_calls": len(journal["fixture_calls"]),
        "fixture_diagnostics": checks,
        "human_reviewed": False,
        "independent_accuracy": None,
        "identity_rechecked": journal.get("identity_rechecked", False),
    }
    lines.extend(
        [
            "",
            "## Earlier and current extraction",
            "",
            (
                "The December 2 journal completed five requests. The original filter accepted four. "
                "Correcting its JSON whitespace check yielded five schema-valid requests and five distinct source-bound facts. "
                "Harbour retained 700 crowns but missed structured election. Archive left the musical-instrument amount null. "
                "Allianz cited 1.11.5 but left the amount null and omitted the structured Policy Schedule requirement. "
                "That run made zero verifier calls."
            ),
            "",
            (
                f"Current run: {metrics['normal_stops']}/5 normal stops, {metrics['schema_valid']} schema-valid responses, "
                f"{metrics['requests_yielding_facts']} requests yielding {len(facts)} distinct accepted facts. "
                f"Recorded {metrics['claim_verifier_calls']} claim and {metrics['fixture_verifier_calls']} challenge verifier calls."
            ),
            "",
        ]
    )
    for f in facts:
        lines.append(
            f"- {f['concept']} ({f['governing_evidence_id']}): value {json.dumps(f['normalized_value'], ensure_ascii=False)}, "
            f"qualifications {[(q['role'], q['source']['evidence_id']) for q in f['qualifications']]}, "
            f"missing information {f['missing_information']}."
        )
    lines.extend(
        [
            "",
            (
                "Challenge expectations are provisional. Inspect model explanations and governing wording for scope errors. "
                "An unavailable manuscript schedule cannot establish a numerical manuscript deductible. "
                "Same-model review supplies a machine assessment. Independent accuracy is unmeasured."
            ),
        ]
    )
    save_new(directory / "extraction_results.json", extracted)
    save_new(
        directory / "verification_results.json",
        {
            "extracted_claims": [{**reviews[f["fact_id"]], "claim": f} for f in facts],
            "verifier_only_challenges": fixtures,
        },
    )
    save_new(directory / "evaluation.json", metrics)
    save_new(
        directory / "model_runtime.json",
        {
            k: journal.get(k)
            for k in (
                "config",
                "runtime",
                "gpu",
                "residency",
                "identity_rechecked",
                "gate",
                "error",
                "package_hash",
            )
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    ex = commands.add_parser("export")
    ex.add_argument("--out", type=Path, default=ZIP)
    base = commands.add_parser("baseline-report")
    base.add_argument("--out", type=Path, required=True)
    im = commands.add_parser("import")
    im.add_argument("results", type=Path)
    im.add_argument("--out", type=Path, required=True)
    diagnostic = commands.add_parser("import-pilot")
    diagnostic.add_argument("results", type=Path)
    diagnostic.add_argument("--out", type=Path, required=True)
    portable = commands.add_parser("bundle-ollama")
    portable.add_argument("--out", type=Path, default=HOME / "ollama_pilot.pyz")
    ollama_import = commands.add_parser("import-ollama")
    ollama_import.add_argument("results", type=Path)
    ollama_import.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "bundle-ollama":
        bundle_runner(args.out)
        print(args.out)
        return
    manifest, indexes = prepare()
    if args.cmd == "export":
        export(args.out, manifest)
        print(args.out, digest(manifest))
        return
    if args.cmd == "baseline-report":
        cases, _ = audit(
            manifest,
            indexes,
            {
                "package_hash": digest(manifest),
                "config": CONFIG,
                "attempts": {},
                "runtime": [],
            },
        )
        args.out.write_text(report(cases))
        return
    journal = read(args.results)
    if args.cmd == "import-ollama":
        import_ollama(manifest, indexes, journal, args.out)
        return
    if journal.get("protocol") == ollama_pilot.PROTOCOL:
        parser.error("Use import-ollama for the Ollama pilot")
    if args.cmd == "import-pilot":
        import_pilot(manifest, indexes, journal, args.out)
        return
    if journal.get("protocol") == "diagnostic_pilot_v1":
        parser.error("Use import-pilot for a diagnostic journal")
    cases, pending = audit(manifest, indexes, journal)
    args.out.mkdir(parents=True, exist_ok=False)
    save_new(
        args.out / "audit.json",
        {
            "package_hash": digest(manifest),
            "config": CONFIG,
            "runtime": journal["runtime"],
            "cases": cases,
            "semantic_verification": "not_checked",
        },
    )
    save_new(
        args.out / "pending.json",
        {"package_hash": digest(manifest), "attempts": pending},
    )
    (args.out / "report.md").write_text(report(cases))
    print(args.out, f"{len(pending)} outstanding requests")


if __name__ == "__main__":
    main()
