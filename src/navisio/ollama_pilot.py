"""Portable Phase A runner. Reads only the frozen ZIP and a loopback Ollama service."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from navisio.ollama_local import BASE, MODEL, Ollama, options

MANIFEST = "e1cf9342aa5f6f568b92b7cd9c46282464d403616bf3dfae920e9b8f64bc6818"
PROTOCOL = "ollama_pilot_v1"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def object_schema(fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


ELECTION_MEANINGS = {
    "yes": "the customer's signed schedule explicitly records election",
    "no": "the customer's signed schedule explicitly records non-election",
    "unknown": "the supplied evidence does not establish the customer's election",
}
ELECTION_INSTRUCTION = ". ".join(
    f"{key}: {value}" for key, value in ELECTION_MEANINGS.items()
)


PROBES = {
    "english": ("What is 2 + 2? Reply with just the number.", None),
    "italian": (
        "Quanti giorni ci sono in una settimana? Rispondi solo con il numero.",
        None,
    ),
    "json": (
        "Return JSON with one integer field named sum giving 3 + 5.",
        object_schema({"sum": {"type": "integer"}}),
    ),
    "activation": (
        (
            "s1: Pump repairs are reimbursed up to ten coins. "
            "s2: Pump repair cover applies only if elected on the signed schedule. "
            "s3: Spare lamps are included automatically. No signed schedule is supplied. "
            "Does pump repair cover require election, which span governs election, "
            "and what does the evidence establish about this customer's election? "
            f"For confirmed, use these evidence states. {ELECTION_INSTRUCTION}. Return JSON."
        ),
        object_schema(
            {
                "requires_election": {"type": "boolean"},
                "governing_span": {"type": "string", "enum": ["s1", "s2", "s3"]},
                "confirmed": {
                    "type": "string",
                    "enum": list(ELECTION_MEANINGS),
                    "description": ELECTION_INSTRUCTION,
                },
            }
        ),
    ),
}


def parse_object(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return obj

    return json.loads(text, object_pairs_hook=unique)


def generation_issue(row):
    if row["finish_reason"] != "stop":
        return row.get("error", row["finish_reason"])
    if not row["response"].strip() or re.search(
        r"(\S)\1{9,}|(?:null\s*[, ]?\s*){5,}", row["response"]
    ):
        return "Empty or repetitive output"
    return None


def activation_issue(answer, expected_confirmation):
    fields = PROBES["activation"][1]["properties"]
    if not isinstance(answer, dict):
        return "Activation schema: expected a JSON object"
    errors = [
        f"{key}: unexpected field" for key in sorted(answer.keys() - fields.keys())
    ]
    expected = {
        "requires_election": True,
        "governing_span": "s2",
        "confirmed": expected_confirmation,
    }
    explanations = {
        "requires_election": "s2 requires a signed election for pump repairs",
        "governing_span": "s2 governs the pump election",
        "confirmed": ELECTION_MEANINGS[expected_confirmation],
    }
    for key, value in expected.items():
        spec = fields[key]
        if key not in answer:
            errors.append(f"{key}: missing required field")
        elif type(answer[key]) is not type(value):
            errors.append(f"{key}: expected JSON {spec['type']}, got {answer[key]!r}")
        elif "enum" in spec and answer[key] not in spec["enum"]:
            errors.append(
                f"{key}: {answer[key]!r} outside allowed values {spec['enum']}"
            )
        elif answer[key] != value:
            errors.append(
                f"{key}: got {answer[key]!r}, expected {value!r} ({explanations[key]})"
            )
    return "; ".join(errors) or None


def smoke_issue(name, row):
    issue = generation_issue(row)
    if issue:
        return issue
    text = row["response"].strip()
    if name in {"english", "italian"}:
        pattern = r"(?:4|four)[.!]?" if name == "english" else r"(?:7|sette)[.!]?"
        return (
            None
            if re.fullmatch(pattern, text, re.IGNORECASE)
            else "Incorrect or unexpected short answer"
        )
    try:
        answer = parse_object(text)
    except ValueError as exc:
        return str(exc)
    if name == "json" and (
        isinstance(answer, dict)
        and set(answer) == {"sum"}
        and type(answer["sum"]) is int
        and answer["sum"] == 8
    ):
        return None
    if name == "activation":
        return activation_issue(answer, expected_confirmation="unknown")
    return "Incorrect schema, answer, activation scope or governing reference"


def pilot_jobs(manifest):
    cases = manifest["cases"]
    for key in ("harbour", "archive"):
        for job in cases[key]["jobs"]:
            yield key, job
    (premium,) = [
        j for j in cases["BIZ-DEV-04"]["jobs"] if "clause_1.11.5_" in j["evidence_id"]
    ]
    yield "BIZ-DEV-04", premium


def record(client, model, messages, schema, limit):
    params = options(limit)
    row = {
        "prompt_hash": digest(messages),
        "schema_hash": digest(schema),
        "options": params,
    }
    start = perf_counter()
    try:
        raw = client.chat(model, messages, schema, params)
        row.update(
            response=raw["message"]["content"],
            finish_reason=raw["done_reason"],
            metrics={
                k: v for k, v in raw.items() if k.endswith(("_duration", "_count"))
            },
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        row.update(finish_reason="error", error=str(exc))
    row["seconds"] = perf_counter() - start
    return row


def probes(client, model):
    for name, (prompt, schema) in PROBES.items():
        row = record(client, model, [{"role": "user", "content": prompt}], schema, 96)
        row["issue"] = smoke_issue(name, row)
        yield name, row


def pilot_facts(case, job, response):
    from .batched import Span, parse_batch
    from .models import Evidence

    ledger = {
        e["evidence_id"]: Evidence(**e) for e in case["frozen"]["input"]["evidence"]
    }
    spans = {}
    for key, (eid, start, end) in job["span_map"].items():
        ev = ledger[eid]
        spans[key] = Span(key, ev, start - ev.start, end - ev.start)
    contents = json.loads(job["messages"][1]["content"])
    return parse_batch(
        response,
        job["schema"],
        *([spans[s["id"]] for s in contents[group]] for group in ("target", "context")),
    )


def run(manifest, client, model, out, review_pilot=False, final_gpu=False):
    review_pilot = review_pilot or final_gpu
    if digest(manifest) != MANIFEST:
        raise ValueError("Expected the original Checkpoint B frozen manifest")
    journal = {
        "protocol": PROTOCOL,
        "smoke_revision": 2,
        "package_hash": MANIFEST,
        "config": manifest["config"],
        "runtime": [],
        "gate": "pending",
        "smoke": {},
        "attempts": {},
    }
    if review_pilot:
        journal.update(
            extraction_revision=3 if final_gpu else 2,
            verifier_calls={},
            frozen_package_config=manifest["config"],
            config={
                "backend": "ollama",
                "model": model,
                "schema_mode": "native_json_schema",
                "generation_options": options(manifest["config"]["max_new_tokens"]),
            },
        )
    if final_gpu:
        journal.update(final_protocol=1, fixture_calls={}, review_errors={})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(journal, stream)

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(journal, ensure_ascii=False, indent=2))
        os.replace(tmp, out)

    try:
        if final_gpu:
            gpu = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.free",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            journal["gpu"] = gpu.stdout.strip()
            if gpu.returncode or "T4" not in journal["gpu"] or model != MODEL:
                raise ValueError(
                    f"Final experiment requires the pinned model and T4 GPU: {gpu.stderr}"
                )
        identity = client.identity(model)
        journal["runtime"].append(
            {**identity, "revision": identity["digest"], "timeout": client.timeout}
        )
        for name, row in probes(client, model):
            journal["smoke"][name] = row
            save()
            print(name, row["issue"] or "passed", flush=True)
        if any(r["issue"] for r in journal["smoke"].values()):
            journal["gate"] = "failed"
            return False
        journal["gate"] = "passed"
        save()
        journal["residency"] = client.api("ps")["models"]
        if final_gpu and not any(
            r.get("digest") == identity["digest"] and r.get("size_vram", 0) > 0
            for r in journal["residency"]
        ):
            raise ValueError(
                "Pinned model has no observed GPU residency after smoke tests"
            )

        def review(fact, evidence, calls):
            from .verification import verify_claim

            def judge(messages, schema):
                verdict = record(client, model, messages, schema, 512)
                calls[fact["fact_id"]] = verdict
                save()
                if problem := generation_issue(verdict):
                    raise ValueError(problem)
                return verdict["response"]

            decision = verify_claim(
                fact, evidence, judge, revision=journal["extraction_revision"]
            )
            if final_gpu and "verification_error" in decision:
                journal["review_errors"][fact["fact_id"]] = decision[
                    "verification_error"
                ]
                save()
            return decision

        for key, job in pilot_jobs(manifest):
            messages = [
                {"role": "system", "content": job["system_prompts"][0]},
                job["messages"][1],
            ]
            if review_pilot:
                from .verification import refined

                messages = refined(messages, journal["extraction_revision"])
            row = record(
                client,
                model,
                messages,
                job["schema"],
                manifest["config"]["max_new_tokens"],
            )
            row.update(
                case=key,
                session=0,
                input_hash=manifest["cases"][key]["frozen"]["input_hash"],
            )
            journal["attempts"][job["id"] + ".0"] = row
            save()
            print(key, job["evidence_id"], row["finish_reason"], flush=True)
            if review_pilot and generation_issue(row) is None:
                case = manifest["cases"][key]
                try:
                    facts, _, _ = pilot_facts(case, job, row["response"])
                except ValueError as exc:
                    row["parse_error"] = str(exc)
                    continue
                for fact in facts:
                    review(
                        fact,
                        case["frozen"]["input"]["evidence"],
                        journal["verifier_calls"],
                    )
        if final_gpu:
            from .pilot_challenges import challenges

            for fact, evidence in challenges(manifest):
                review(fact, evidence, journal["fixture_calls"])
        if client.identity(model) != identity:
            raise ValueError("Model identity changed during the pilot")
        journal["identity_rechecked"] = True
        return not journal.get("review_errors") and all(
            generation_issue(r) is None for r in journal["attempts"].values()
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        journal["error"] = str(exc)
        raise
    finally:
        save()
        print(out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final-gpu", action="store_true")
    parser.add_argument("--review-pilot", action="store_true")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--origin", default=BASE)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    with ZipFile(args.input) as archive:
        manifest = json.loads(archive.read("experiment.json"))
    return int(
        not run(
            manifest,
            Ollama(args.origin, args.timeout),
            args.model,
            args.out,
            args.review_pilot,
            args.final_gpu,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
