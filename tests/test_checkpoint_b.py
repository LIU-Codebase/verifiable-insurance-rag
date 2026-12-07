# ruff: noqa: S102 -- executes only checked-in notebook cells in the mock runtime.
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from navisio.frozen import digest

DIRECTORY = Path(__file__).resolve().parents[1] / "experiments/colab"
spec = importlib.util.spec_from_file_location(
    "checkpoint_b", DIRECTORY / "checkpoint_b.py"
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


@pytest.fixture(scope="module")
def prepared():
    if not (pilot.CPU / "harbour/input.json").exists():
        pytest.skip("integration test requires the frozen Phase 3B run")
    return pilot.prepare()


def blank(manifest):
    return {
        "package_hash": digest(manifest),
        "config": pilot.CONFIG,
        "attempts": {},
        "runtime": [{"revision": pilot.CONFIG["revision"]}],
    }


def test_package_reproducible_exact_checkpoint_a_plan(prepared, tmp_path):
    manifest, _ = prepared
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    pilot.export(a, manifest)
    pilot.export(b, manifest)
    assert a.read_bytes() == b.read_bytes()
    with ZipFile(a) as z:
        assert z.namelist() == ["experiment.json"]
        data = json.loads(z.read("experiment.json"))
    assert set(data["cases"]) == set(pilot.CASES)
    assert sum(len(c["jobs"]) for c in data["cases"].values()) == 16
    case = data["cases"][pilot.REAL]
    old = pilot.read(pilot.ROOT / "outputs/checkpoint-a/bounded.json")
    assert old["input_hash"] == case["frozen"]["input_hash"]
    original_spans = {k: v for row in old["products"] for k, v in row["spans"].items()}
    for job, batch in zip(
        case["jobs"], (b for r in old["products"] for b in r["batches"]), strict=True
    ):
        content = json.loads(job["messages"][1]["content"])
        for attr in ("target", "context"):
            assert [s["id"] for s in content[attr]] == batch[attr]
        assert job["omitted_context"] == batch["omitted_context"]
        for span_id, (eid, start, end) in job["span_map"].items():
            assert original_spans[span_id] == {
                "evidence_id": eid,
                "start": start,
                "end": end,
            }
    assert set(data) == {"version", "config", "correction", "cases"}
    assert all(c.keys() == {"frozen", "jobs"} for c in data["cases"].values())


def notebook_cells():
    # Interactive Colab sessions can add scratch/magic cells; exercise each protocol cell by ID.
    cells = {c["id"]: c for c in pilot.read(DIRECTORY / "checkpoint_b.ipynb")["cells"]}
    return ["".join(cells[f"diagnostic-{i}"]["source"]) for i in range(1, 5)]


def test_notebook_cells_parse():
    for cell in notebook_cells():
        compile(cell, "checkpoint_b.ipynb", "exec")


def test_notebook_journal_resume_and_local_corrective_replay(prepared, tmp_path):
    manifest, indexes = prepared
    setup, _, _, infer = pilot.read(
        Path(__file__).parent / "fixtures/checkpoint_b_legacy_cells.json"
    )
    pilot.export(tmp_path / "checkpoint_b_input.zip", manifest)
    (tmp_path / "drive/MyDrive").mkdir(parents=True)
    env = {}
    exec(setup.replace("/content", str(tmp_path)), env)
    env["session"]["revision"] = pilot.CONFIG["revision"]
    fact = {
        "concept": "term",
        "primary": "",
        "value": "entirely invented",
        "qualifications": [],
        "missing_information": [],
    }

    def generate(messages):
        target = json.loads(messages[1]["content"])["target"][0]["id"]
        proposal = {**fact, "primary": target}
        if pilot.CORRECTION in messages[0]["content"]:
            proposal["value"] = None
        return {
            "finish_reason": "stop",
            "response": json.dumps({"facts": [proposal], "abstentions": []}),
        }

    env["generate"] = generate
    run = infer.replace("/content", str(tmp_path))
    exec(run, env)
    case_results, queue = pilot.audit(manifest, indexes, pilot.read(env["result_path"]))
    assert len(queue) == 16
    assert all(
        not c["accepted"]
        and c["attempts"][0]["rejected"][0]["proposal"]["value"] == "entirely invented"
        for c in case_results.values()
    )
    (tmp_path / "pending.json").write_text(
        json.dumps({"package_hash": digest(manifest), "attempts": queue})
    )
    exec(run, env)
    before = env["result_path"].read_bytes()
    exec(run, env)
    assert before == env["result_path"].read_bytes()
    audited, queue = pilot.audit(manifest, indexes, pilot.read(env["result_path"]))
    assert not queue
    assert audited["harbour"]["accepted"][0]["semantic_verification"] == "not_checked"
    assert audited[pilot.REAL]["previous"]["valid"] == 16
    assert "unscored" in pilot.report(audited)


@pytest.mark.parametrize(
    "damage", ["package", "foreign", "prompt", "source", "revision", "retry"]
)
def test_mismatched_results_rejected(prepared, damage):
    manifest, indexes = prepared
    journal = blank(manifest)
    case = manifest["cases"]["archive"]
    job = case["jobs"][0]
    row = {
        "case": "archive",
        "session": 0,
        "input_hash": case["frozen"]["input_hash"],
        "seconds": 0.1,
        "prompt_hash": digest(
            [
                {"role": "system", "content": job["system_prompts"][0]},
                job["messages"][1],
            ]
        ),
        "finish_reason": "stop",
        "response": "{}",
    }
    aid = job["id"] + ".0"
    if damage == "package":
        journal["package_hash"] = "elsewhere"
    elif damage == "foreign":
        aid = "unknown.0"
    elif damage == "prompt":
        row["prompt_hash"] = "elsewhere"
    elif damage == "source":
        row["input_hash"] = "elsewhere"
    elif damage == "revision":
        journal["runtime"][0]["revision"] = "other"
    else:
        aid = job["id"] + ".1"
    journal["attempts"][aid] = row
    with pytest.raises(ValueError):
        pilot.audit(manifest, indexes, journal)


def test_partial_input_reports_missing_and_runtime_errors(prepared):
    manifest, indexes = prepared
    journal = blank(manifest)
    cases, queue = pilot.audit(manifest, indexes, journal)
    assert len(queue) == 16 and "pending" in pilot.report(cases)
    j = manifest["cases"]["archive"]["jobs"][0]
    journal["attempts"][j["id"] + ".0"] = {
        "case": "archive",
        "input_hash": cases["archive"]["input_hash"],
        "seconds": 0.2,
        "session": 0,
        "prompt_hash": digest(
            [{"role": "system", "content": j["system_prompts"][0]}, j["messages"][1]]
        ),
        "finish_reason": "error",
        "error": "out of memory",
    }
    cases, queue = pilot.audit(manifest, indexes, journal)
    assert cases["archive"]["attempts"][0]["status"] == "runtime_error"
    assert len(queue) == 15 and len(cases["archive"]["unresolved"]) == 2


def diagnostic_helpers():
    import itertools
    import math
    import re
    from collections import Counter

    env = {
        "Counter": Counter,
        "itertools": itertools,
        "math": math,
        "re": re,
        "json": json,
    }
    exec(notebook_cells()[2], env)
    return env


def test_diagnostic_guard_and_probes():
    h = diagnostic_helpers()
    assert h["looping"]([0, 330] * 8) and h["looping"]([2921] * 16)
    assert h["looping"]([1, 2, 3] * 6)
    assert not h["looping"](list(range(20)))
    assert h["repetition"]([0, 0, 0, 20])["longest_run"] == 3
    for name, response in [
        ("english", "2 + 2 = 4."),
        ("italian", "In una settimana ci sono sette giorni."),
        ("json", '{"count": 2}'),
        ("clause", "9"),
    ]:
        row = {"finish_reason": "stop", "logits_finite": True, "response": response}
        assert h["smoke_ok"](name, row)
        assert not h["smoke_ok"](name, {**row, "logits_finite": False})
        assert not h["smoke_ok"](name, {**row, "response": "4!!!!!"})
    assert not h["smoke_ok"]("json", {**row, "response": '{"n":true}'})


@pytest.mark.parametrize(
    "profile,healthy,count",
    [
        ("baseline", True, 5),
        ("baseline", False, 0),
        ("dense_control", True, 0),
        ("nf4_compute_fp32", True, 5),
    ],
)
def test_diagnostic_pilot_and_import(prepared, tmp_path, profile, healthy, count):
    manifest, indexes = prepared
    env = diagnostic_helpers()
    journal = {
        **blank(manifest),
        "smoke": {},
        "gate": "pending",
        "protocol": "diagnostic_pilot_v1",
    }
    journal["runtime"][0].update(
        profile=profile,
        model=pilot.CONFIG["model"],
        compute_dtype="float32" if profile == "nf4_compute_fp32" else "float16",
    )

    def generate(messages, limit):
        if len(messages) == 1:
            text = dict(
                zip(
                    env["prompts"].values(),
                    ["4", "Sette giorni.", '{"n":7}', "9"],
                    strict=True,
                )
            )[messages[0]["content"]]
            if not healthy:
                text = "!" * 16
            assert limit == 40
        else:
            assert healthy and profile != "dense_control"
            primary = json.loads(messages[1]["content"])["target"][0]["id"]
            text = json.dumps(
                {
                    "facts": [],
                    "abstentions": [{"primary": primary, "reason": "missing_evidence"}],
                }
            )
        return {
            "finish_reason": "stop",
            "logits_finite": True,
            "response": text,
            "seconds": 0.1,
            "prompt_tokens": 12,
            "output_tokens": 5,
            "repetition": {"longest_run": 2},
        }

    env.update(
        manifest=manifest,
        cfg=pilot.CONFIG,
        journal=journal,
        generate=generate,
        save=lambda: None,
        result_path="mock",
        digest=digest,
        control=profile == "dense_control",
    )
    if healthy:
        exec(notebook_cells()[3], env)
    else:
        with pytest.raises(RuntimeError, match="Smoke gate failed"):
            exec(notebook_cells()[3], env)
    assert len(journal["attempts"]) == count
    out = tmp_path / "imported"
    pilot.import_pilot(manifest, indexes, journal, out)
    assert not (out / "pending.json").exists()
    assert len(pilot.read(out / "audit.json")["attempts"]) == count
    if count:
        assert all(
            a["status"] == "valid"
            for case in pilot.read(out / "audit.json")["cases"].values()
            for a in case["attempts"]
        )
        journal["gate"] = "failed"
        with pytest.raises(ValueError, match="passing smoke gate"):
            pilot.import_pilot(manifest, indexes, journal, tmp_path / "bad")
