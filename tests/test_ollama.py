import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from test_checkpoint_b import pilot

from navisio.ollama_local import MODEL, MODEL_DIGEST, Ollama
from navisio.ollama_pilot import PROBES, activation_issue, smoke_issue
from navisio.provider import OllamaProvider, Settings


@pytest.fixture
def service():
    calls = []
    replies = {
        "english": "4",
        "italian": "sette",
        "json": '{"sum":8}',
        "activation": json.dumps(
            {"requires_election": True, "governing_span": "s2", "confirmed": "unknown"}
        ),
    }

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, obj, code=200):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_GET(self):
            data = {
                "/api/version": {"version": "mock"},
                "/api/ps": {"models": []},
                "/api/tags": {"models": [{"name": MODEL, "digest": MODEL_DIGEST}]},
            }
            self.send_json(data[self.path])

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/show":
                self.send_json(
                    {"details": {"format": "gguf", "quantization_level": "Q4_K_M"}}
                )
                return
            calls.append(body)
            msg = body["messages"][-1]["content"]
            reply = next(
                (
                    replies[name]
                    for name, (prompt, _) in PROBES.items()
                    if msg == prompt
                ),
                None,
            )
            if reply is None and "claim" in json.loads(msg):
                claim = json.loads(msg)["claim"]
                reply = json.dumps(
                    {
                        "status": "requires_review",
                        "evidence_ids": [claim["governing_evidence_id"]],
                        "explanation": "Scope needs review.",
                        "missing_qualifications": [],
                    }
                )
            if reply is None:
                target = json.loads(msg)["target"][0]["id"]
                reply = json.dumps(
                    {
                        "facts": [
                            {
                                "concept": "term",
                                "primary": target,
                                "value": None,
                                "missing_information": [],
                                "qualifications": [],
                            }
                        ],
                        "abstentions": [],
                    }
                )
            self.send_json(
                {
                    "done": True,
                    "done_reason": "stop",
                    "model": MODEL,
                    "message": {"content": reply},
                    "eval_count": 12,
                    "total_duration": 300,
                }
            )

    server = HTTPServer(("127.0.0.1", 0), Mock)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls, replies
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("fail", [False, True])
def test_portable_runner_over_http_and_corpus_import(tmp_path, service, fail):
    origin, calls, replies = service
    if not (pilot.CPU / "harbour/input.json").exists():
        pytest.skip("integration test requires frozen evidence")
    if fail:
        replies["activation"] = replies["activation"].replace("s2", "s3")
    manifest, indexes = pilot.prepare()
    archive, runner, out = [
        tmp_path / p for p in ("input.zip", "runner.pyz", "result.json")
    ]
    pilot.export(archive, manifest)
    pilot.bundle_runner(runner)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(runner),
            "--origin",
            origin,
            "--input",
            str(archive),
            "--out",
            str(out),
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
    )
    assert completed.returncode == int(fail), completed.stderr
    journal = pilot.read(out)
    assert len(calls) == (4 if fail else 9)
    assert isinstance(calls[3]["format"], dict) and calls[3]["stream"] is False
    assert all(
        c["options"]["seed"] == 0 and c["options"]["temperature"] == 0 for c in calls
    )
    dest = tmp_path / "review"
    pilot.import_ollama(manifest, indexes, journal, dest)
    cases = pilot.read(dest / "audit.json")["cases"]
    if fail:
        assert journal["gate"] == "failed" and not journal["attempts"]
        return
    assert all(
        c["accepted"] and c["accepted"][0]["semantic_verification"] == "not_checked"
        for c in cases.values()
    )
    assert len(cases["BIZ-DEV-04"]["attempts"]) == 1
    assert calls[-1]["options"]["num_predict"] == 768
    last = list(journal["attempts"].values())[-1]
    proposal = json.loads(last["response"])
    proposal["facts"][0]["primary"] = "foreign"
    last["response"] = json.dumps(proposal)
    pilot.import_ollama(manifest, indexes, journal, tmp_path / "bad-binding")
    assert (
        pilot.read(tmp_path / "bad-binding/audit.json")["cases"]["BIZ-DEV-04"][
            "attempts"
        ][0]["status"]
        == "invalid_response"
    )
    last["schema_hash"] = "other"
    with pytest.raises(ValueError, match="schema"):
        pilot.import_ollama(manifest, indexes, journal, tmp_path / "altered")


@pytest.mark.parametrize(
    "name,bad",
    [
        ("english", "!" * 20),
        ("json", '{"sum":true}'),
        ("json", '{"sum":4,"sum":8}'),
        ("italian", "8"),
        ("activation", '{"confirmed":"yes"}'),
    ],
)
def test_semantically_failed_probe(name, bad):
    assert smoke_issue(name, {"response": bad, "finish_reason": "stop"})


def test_provider_protocol_and_local_only(service):
    origin, calls, _ = service
    for invalid in (
        "https://remote.test",
        "http://127.0.0.1@remote.test",
        "http://127.0.0.1/proxy",
    ):
        with pytest.raises(ValueError):
            Ollama(invalid)
    prompt, schema = PROBES["json"]
    completion = OllamaProvider().complete(
        [{"role": "user", "content": prompt}],
        schema,
        Settings(MODEL, origin, max_tokens=40),
    )
    assert json.loads(completion.content) == {"sum": 8}
    assert calls[0]["format"] == schema and calls[0]["options"]["num_predict"] == 40


def test_colab_cells_compile():
    p = Path(__file__).resolve().parents[1] / "experiments/colab/phase_a_ollama.ipynb"
    # Colab users may insert inspection cells containing IPython shell magics.
    cells = {c["id"]: c for c in json.loads(p.read_text())["cells"]}
    for index in range(1, 4):
        compile("".join(cells[f"phase-a-{index}"]["source"]), str(p), "exec")


@pytest.mark.parametrize(
    "expected,reported,passes",
    [
        ("unknown", "unknown", True),
        ("unknown", "no", False),
        ("unknown", "yes", False),
        ("no", "no", True),
        ("no", "unknown", False),
        ("yes", "yes", True),
    ],
)
def test_customer_election_states(expected, reported, passes):
    # Reference scenarios respectively omit the schedule, explicitly decline, or elect.
    answer = {"requires_election": True, "governing_span": "s2", "confirmed": reported}
    issue = activation_issue(answer, expected)
    if passes:
        assert issue is None
    else:
        assert issue.startswith(f"confirmed: got {reported!r}, expected {expected!r}")
        assert "governing_span" not in issue


def test_activation_diagnostics_separate_schema_and_scope():
    issue = activation_issue(
        {"requires_election": 1, "governing_span": "s3"}, "unknown"
    )
    assert "requires_election: expected JSON boolean" in issue
    assert "governing_span: got 's3', expected 's2'" in issue
    assert "confirmed: missing required field" in issue


def test_original_failed_journal_remains_replayable(tmp_path):
    if not (pilot.CPU / "harbour/input.json").exists():
        pytest.skip("integration test requires frozen evidence")
    manifest, indexes = pilot.prepare()
    row = {
        "prompt_hash": "4749f84800a1617e44c0a0716ceab3b91be8fc1ab53c12c8b2ed06642499aa2a",
        "schema_hash": "c9ded3b79770c6c183b67da6ada75829fdcffd994bcc306966a63ff202a7ed54",
        "options": {"num_ctx": 8192, "num_predict": 96, "temperature": 0, "seed": 0},
        "response": '{"requires_election":true,"governing_span":"s2","confirmed":"no"}',
        "seconds": 1.79,
        "finish_reason": "stop",
        "issue": "Incorrect schema, answer, activation scope or governing reference",
    }
    journal = {
        "protocol": "ollama_pilot_v1",
        "package_hash": pilot.digest(manifest),
        "config": pilot.CONFIG,
        "runtime": [
            {
                "revision": MODEL_DIGEST,
                "digest": MODEL_DIGEST,
                "model": MODEL,
                "version": "0.13.5",
                "details": {"format": "gguf", "quantization_level": "Q4_K_M"},
            }
        ],
        "gate": "failed",
        "smoke": {"activation": row},
        "attempts": {},
    }
    pilot.import_ollama(manifest, indexes, journal, tmp_path / "original")
    journal["smoke_revision"] = 2
    with pytest.raises(ValueError, match="Smoke check or prompt mismatch"):
        pilot.import_ollama(manifest, indexes, journal, tmp_path / "mismatched")


def test_revised_portable_pilot_and_verdict_replay(tmp_path, service):
    if not (pilot.CPU / "harbour/input.json").exists():
        pytest.skip("integration test requires frozen evidence")
    origin, calls, _ = service
    manifest, indexes = pilot.prepare()
    archive, runner, out = (tmp_path / p for p in ("e.zip", "tool.pyz", "j.json"))
    pilot.export(archive, manifest)
    pilot.bundle_runner(runner)
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(runner),
            "--review-pilot",
            "--input",
            str(archive),
            "--origin",
            origin,
            "--out",
            str(out),
        ],
        cwd=tmp_path,
        check=True,
    )
    journal = pilot.read(out)
    assert (
        journal["config"]["backend"] == "ollama"
        and journal["frozen_package_config"] == manifest["config"]
    )
    assert len(calls) == 14 and len(journal["verifier_calls"]) == 5
    pilot.import_ollama(manifest, indexes, journal, tmp_path / "audit")
    audit = pilot.read(tmp_path / "audit/audit.json")
    assert all(
        v["model_verdict"]["status"] == "requires_review"
        for v in audit["verification"].values()
    )
    assert all(not v["human_reviewed"] for v in audit["verification"].values())
    assert all(
        c["json_valid"] and c["schema_valid"]
        for case in audit["cases"].values()
        for c in case["attempts"]
    )


def test_final_gpu_challenges_round_trip(tmp_path, service, monkeypatch):
    from navisio import ollama_pilot

    origin, calls, _ = service
    manifest, indexes = pilot.prepare()
    client = Ollama(origin, 10)
    api = client.api

    def resident(route, *args):
        if route == "ps":
            return {"models": [{"digest": MODEL_DIGEST, "size_vram": 1024}]}
        return api(route, *args)

    monkeypatch.setattr(client, "api", resident)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess([], 0, "Tesla T4", ""),
    )
    path = tmp_path / "final.json"
    assert ollama_pilot.run(manifest, client, MODEL, path, final_gpu=True)
    journal = pilot.read(path)
    assert len(calls) == 19 and len(journal["fixture_calls"]) == 5
    output = tmp_path / "import"
    pilot.import_ollama(manifest, indexes, journal, output)
    metrics = pilot.read(output / "evaluation.json")
    assert (
        metrics["requests_yielding_facts"] == 5
        and metrics["fixture_verifier_calls"] == 5
    )
    assert metrics["independent_accuracy"] is None
    challenges = pilot.read(output / "verification_results.json")[
        "verifier_only_challenges"
    ]
    assert all(
        v["model_verdict"]["status"] == "requires_review" for v in challenges.values()
    )
    extraction = [
        c["messages"] for c in calls if '"target"' in c["messages"][-1]["content"]
    ]
    assert len(extraction) == 5
    for v in challenges.values():
        assert all(v["claim"]["claim"] not in str(messages) for messages in extraction)
    journal["fixture_calls"]["v01"]["prompt_hash"] = "changed"
    pilot.import_ollama(manifest, indexes, journal, tmp_path / "tampered")
    reviews = pilot.read(tmp_path / "tampered/verification_results.json")
    assert (
        reviews["verifier_only_challenges"]["v01"]["verification_error"]
        == "Verifier request mismatch"
    )
