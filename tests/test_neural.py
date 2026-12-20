"""Max-performance mode with stand-in models: ranking plumbing, quote checks, conflicts, report."""

import json
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from navisio.neural.answer import AnswerWriter, locate, verify
from navisio.neural.retrieval import NeuralRanker
from navisio.report import to_html, to_markdown
from navisio.service import Service

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["zurich_impresa_2023", "allianz_impresa_sicura_2026"]
Q = "If the weight of snow makes the roof collapse, are we covered?"


class HashEmbedder:
    """Bag-of-words hashing 'embedding' (English snow -> Italian neve via a tiny lexicon)."""

    model_name = "test-hash"
    lexicon = {"snow": "neve", "roof": "tetto", "collapse": "crollo"}  # noqa: RUF012

    def encode(self, texts):
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, hash(self.lexicon.get(w, w)) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class OverlapReranker:
    model_name = "test-overlap"

    def score(self, query, texts):
        words = {
            HashEmbedder.lexicon.get(w, w) for w in re.findall(r"\w+", query.lower())
        }
        return [float(sum(w in t.lower() for w in words)) for t in texts]


class FakeOllama:
    """Returns one valid quote, one invented quote and a wrong status for Zurich."""

    def __init__(self):
        self.messages = None

    def chat(self, model, messages, schema, options):
        self.messages = messages
        ids = re.findall(r"\[chunk_id: ([^\]]+)\]", messages[1]["content"])
        z = next(i for i in ids if i.startswith("zurich"))
        a = next(i for i in ids if i.startswith("allianz"))
        body = {
            "documents": [
                {
                    "doc_id": "zurich_impresa_cga",
                    "answer": "Covered.",
                    "status": "covered_in_base_terms",
                    "points": [
                        {
                            "statement": "invented",
                            "chunk_id": z,
                            "quote": "questa frase non esiste nel contratto",
                        }
                    ],
                },
                {
                    "doc_id": "allianz_impresa_sicura_2026",
                    "answer": "Optional add-on.",
                    "status": "optional_add_on",
                    "points": [
                        {
                            "statement": "snow overload",
                            "chunk_id": a,
                            "quote": "QUOTE_A",
                        }
                    ],
                },
            ],
            "comparison": "Both need the schedule.",
        }
        self.quote_chunk = a
        return {
            "message": {"content": json.dumps(body)},
            "eval_count": 10,
            "prompt_eval_count": 100,
        }


@pytest.fixture(scope="module")
def service():
    s = Service(ROOT / "data" / "document_registry.json")
    return s


def test_locate_is_whitespace_insensitive_and_exact():
    text = "Sono esclusi i danni\n causati da  sovraccarico neve; altro"
    span = locate(text, "causati da sovraccarico neve")
    assert text[span[0] : span[1]].split() == ["causati", "da", "sovraccarico", "neve"]
    assert locate(text, "neve sul tetto della casa") is None


def test_neural_ranker_finds_snow_articles(service):
    ranker = NeuralRanker(HashEmbedder(), OverlapReranker())
    cands, debug = ranker.candidates(
        service.corpus, ["zurich_impresa_cga", "allianz_impresa_sicura_2026"], Q
    )
    assert any(
        "neve" in u.heading.lower() for u in cands["allianz_impresa_sicura_2026"]
    )
    assert (
        all(len(v) == 3 for v in cands.values())
        and debug["zurich_impresa_cga"][0]["article"]
    )


def test_max_mode_checks_quotes_and_flags_conflicts(service, monkeypatch):
    fake = FakeOllama()
    writer = AnswerWriter(client=fake)
    real_chat = fake.chat

    def chat(model, messages, schema, options):
        reply = real_chat(model, messages, schema, options)
        chunk = service.corpus.documents["allianz_impresa_sicura_2026"].chunks[
            fake.quote_chunk
        ]
        body = json.loads(reply["message"]["content"])
        body["documents"][1]["points"][0]["quote"] = " ".join(chunk.text.split()[:12])
        reply["message"]["content"] = json.dumps(body)
        return reply

    fake.chat = chat
    service.enable_max(NeuralRanker(HashEmbedder(), OverlapReranker()), writer)
    try:
        r = service.analyze(Q, DOCS, mode="max")
        fast = service.analyze(Q, DOCS)
    finally:
        service.enable_max(None, None)
    ans = r["review_supplement"]["model_answer"]
    z, a = ans["documents"]
    assert z["points"] == [] and z["rejected_points"] and not z["supported"]
    assert a["points"][0]["verified"] and a["supported"]
    chunk = service.corpus.documents["allianz_impresa_sicura_2026"].chunks[
        a["points"][0]["source"]["chunk_id"]
    ]
    s = a["points"][0]["source"]
    assert chunk.text[s["start"] : s["end"]] == s["quote"]
    assert any(
        c["doc_id"] == "zurich_impresa_cga"
        and c["model_status"] == "covered_in_base_terms"
        for c in ans["conflicts"]
    )
    assert (
        r["facts"] == fast["facts"] and r["comparisons"] == fast["comparisons"]
    )  # frozen output untouched
    md, page = to_markdown(r["report"]), to_html(r["report"])
    assert (
        "Answer (model-written" in md
        and "quotes checked" in page
        and "invented" not in md
    )
    assert r["timing"]["ranking_seconds"] >= 0 and "answer_seconds" in r["timing"]


def test_max_mode_requires_enabling(service):
    from navisio.service import ServiceError

    with pytest.raises(ServiceError, match="max mode"):
        service.analyze(Q, DOCS, mode="max")


def test_verify_rejects_chunk_from_another_document(service):
    found = {
        "documents": [{"doc_id": "zurich_impresa_cga", "status": "provision_found"}]
    }
    cid = next(iter(service.corpus.documents["allianz_impresa_sicura_2026"].chunks))
    text = service.corpus.documents["allianz_impresa_sicura_2026"].chunks[cid].text
    raw = {
        "documents": [
            {
                "doc_id": "zurich_impresa_cga",
                "answer": "x",
                "status": "conditional",
                "points": [{"statement": "s", "chunk_id": cid, "quote": text[:60]}],
            }
        ]
    }
    out = verify(
        raw, found, {cid: ("allianz_impresa_sicura_2026", text)}, service.corpus
    )
    assert out["rejected_points"] == 1 and out["documents"][0]["points"] == []


def _script(monkeypatch, client_factory):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_max_eval", ROOT / "scripts" / "run_max_eval.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STEmbedder", lambda *a, **k: HashEmbedder())
    monkeypatch.setattr(mod, "STReranker", lambda *a, **k: OverlapReranker())

    class Writer(AnswerWriter):
        def __init__(self, *a, **k):
            super().__init__(client=client_factory(), retry_wait=0)

    monkeypatch.setattr(mod, "AnswerWriter", Writer)
    return mod


class CrashingOllama(FakeOllama):
    """Fails like an out-of-memory runner: always, or only on the first call."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def chat(self, model, messages, schema, options):
        if self.failures:
            self.failures -= 1
            raise ValueError(
                'Ollama chat HTTP 500: {"error":"model runner has unexpectedly stopped"}'
            )
        return super().chat(model, messages, schema, options)


def test_run_max_eval_two_phases_and_resume(tmp_path, monkeypatch):
    out = tmp_path / "max"
    mod = _script(monkeypatch, FakeOllama)
    ids = ["BIZ-HO-04", "BIZ-HC-06", "BIZ-HD-02"]
    assert (
        mod.main(
            ["--phase", "rank", "--out", str(out), "--device", "cpu", "--only", *ids]
        )
        == 0
    )
    assert set(json.loads((out / "rankings.json").read_text())["questions"]) == set(ids)
    assert mod.main(["--phase", "answer", "--out", str(out), "--only", *ids[:2]]) == 0
    assert len((out / "all_results.jsonl").read_text().splitlines()) == 2
    assert (
        mod.main(["--phase", "answer", "--out", str(out), "--resume", "--only", *ids])
        == 0
    )
    lines = [
        json.loads(x) for x in (out / "all_results.jsonl").read_text().splitlines()
    ]
    assert [x["question_id"] for x in lines] == ids
    summary = json.loads((out / "summary.json").read_text())
    assert summary["questions"] == 3 and summary["errors"] == 0
    assert (out / "timings.csv").read_text().count("\n") == 4 and (
        out / "reports" / "BIZ-HD-02.html"
    ).exists()


def test_runner_crash_is_retried_then_recorded(tmp_path, monkeypatch):
    out = tmp_path / "max"
    mod = _script(
        monkeypatch, lambda: CrashingOllama(failures=1)
    )  # one crash, then success
    assert (
        mod.main(
            [
                "--phase",
                "all",
                "--out",
                str(out),
                "--device",
                "cpu",
                "--only",
                "BIZ-HO-04",
            ]
        )
        == 0
    )
    row = json.loads((out / "all_results.jsonl").read_text())
    assert row["max"]["review_supplement"]["model_answer"]["attempts"] == 2
    mod = _script(monkeypatch, lambda: CrashingOllama(failures=99))  # never recovers
    assert (
        mod.main(["--phase", "answer", "--out", str(out), "--only", "BIZ-HO-04"]) == 0
    )
    summary = json.loads((out / "summary.json").read_text())
    assert (
        summary["errors"] == 1
        and "runner has unexpectedly stopped" in (out / "timings.csv").read_text()
    )


def test_locate_matches_curly_quote_marks():
    from navisio.neural.answer import locate

    text = "La garanzia è estesa alle “Cose assicurate” (def. al punto 2.4) dal crollo dell’edificio."
    assert (
        locate(
            text,
            'estesa alle "Cose assicurate" (def. al punto 2.4) dal crollo dell\'edificio',
        )
        is not None
    )
    assert (
        locate(text, "estesa alle Cose assicurate (def. al punto 2.4)") is None
    )  # dropped marks are not exact


def test_verify_relocates_miscopied_chunk_id_only_within_shown_chunks():
    from types import SimpleNamespace

    from navisio.neural.answer import verify

    chunk_a = SimpleNamespace(
        text="Primo testo del contratto qualsiasi.", pages=(1,), heading_path="A"
    )
    chunk_b = SimpleNamespace(
        text="Il termine è di 30 giorni dalla scadenza.", pages=(2,), heading_path="B"
    )
    corpus = SimpleNamespace(
        documents={"d": SimpleNamespace(chunks={"a": chunk_a, "b": chunk_b})}
    )
    found = {"documents": [{"doc_id": "d", "status": "provision_found"}]}
    raw = {
        "documents": [
            {
                "doc_id": "d",
                "status": "covered_in_base_terms",
                "answer": "x",
                "points": [
                    {
                        "statement": "s",
                        "chunk_id": "a",
                        "quote": "Il termine è di 30 giorni dalla scadenza",
                    },
                    {
                        "statement": "t",
                        "chunk_id": "a",
                        "quote": "testo che non esiste nel contratto",
                    },
                ],
            }
        ]
    }
    shown = {"a": ("d", chunk_a.text), "b": ("d", chunk_b.text)}
    out = verify(raw, found, shown, corpus)
    points = out["documents"][0]["points"]
    assert points[0]["source"]["chunk_id"] == "b" and points[0]["cited_chunk_id"] == "a"
    assert out["rejected_points"] == 1
    out = verify(
        raw, found, {"a": shown["a"]}, corpus
    )  # chunk b was not shown to the model: no relocation
    assert out["rejected_points"] == 2


def test_reverify_script_rechecks_a_finished_run(tmp_path, monkeypatch):
    import importlib.util

    out = tmp_path / "max"
    mod = _script(monkeypatch, FakeOllama)
    assert (
        mod.main(
            [
                "--phase",
                "all",
                "--out",
                str(out),
                "--device",
                "cpu",
                "--only",
                "BIZ-HO-04",
                "BIZ-HC-06",
            ]
        )
        == 0
    )
    spec = importlib.util.spec_from_file_location(
        "reverify_max", ROOT / "scripts" / "reverify_max.py"
    )
    rev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rev)
    assert (
        rev.main([str(out / "all_results.jsonl"), "--out", str(tmp_path / "rev")]) == 0
    )
    before = json.loads((out / "summary.json").read_text())
    after = json.loads((tmp_path / "rev" / "summary.json").read_text())
    assert (
        after["questions"] == 2
        and after["verified_points"] == before["verified_points"]
    )
    row = json.loads(
        (tmp_path / "rev" / "all_results.jsonl").read_text().splitlines()[0]
    )
    assert row["max"]["review_supplement"]["model_answer"]["reverified"] is True
    assert (tmp_path / "rev" / "reports" / "BIZ-HO-04.html").exists()


class SpyRanker:
    """Records which documents the hybrid mode sends to neural search."""

    def __init__(self, inner):
        self.inner, self.asked = inner, []

    def candidates(self, corpus, doc_ids, question, k=3):
        self.asked.append(list(doc_ids))
        return self.inner.candidates(corpus, doc_ids, question)


def test_hybrid_keeps_rule_articles_and_grounds_the_model(service, monkeypatch):
    from navisio.neural.answer import AnswerWriter
    from navisio.supplement import provisions

    fake = FakeOllama()
    spy = SpyRanker(NeuralRanker(HashEmbedder(), OverlapReranker()))
    docs = ["zurich_impresa_2023", "allianz_impresa_sicura_2026"]
    ids = ["zurich_impresa_cga", "allianz_impresa_sicura_2026"]
    service.enable_max(spy, AnswerWriter(client=fake, retry_wait=0))
    try:
        q = "Within how many days must a theft be reported to Zurich and Allianz?"
        assert all(provisions.rules_confident(service.corpus, d, q) for d in ids)
        r = service.analyze(q, docs, mode="hybrid")
        assert spy.asked == [] and "ranking_seconds" not in r["timing"]
        gov = r["review_supplement"]["governing_provisions"]
        assert gov["ranker"] == "lexical" and {
            d["selection"] for d in gov["documents"]
        } == {"rules"}
        fast = service.analyze(q, docs)["review_supplement"]["governing_provisions"]
        assert [p["article"] for d in gov["documents"] for p in d["provisions"]] == [
            p["article"] for d in fast["documents"] for p in d["provisions"]
        ]
        prompt = fake.messages[1]["content"]
        assert "Passages: articles chosen by the rule-based finder" in prompt
        assert "never contradict them" in fake.messages[0]["content"]

        q2 = "If the business moves its stock and machinery to a new address, does the cover follow them?"
        assert not any(provisions.rules_confident(service.corpus, d, q2) for d in ids)
        r2 = service.analyze(q2, docs, mode="hybrid")
        assert spy.asked == [ids]
        gov2 = r2["review_supplement"]["governing_provisions"]
        assert gov2["ranker"] == "neural" and {
            d["selection"] for d in gov2["documents"]
        } == {"neural"}
    finally:
        service.enable_max(None, None)


def test_fact_lines_and_not_found_points_dropped(service):
    from navisio.neural.answer import verify
    from navisio.service import _fact_lines

    facts = [
        {
            "doc_id": "d",
            "concept": "notice",
            "normalized_value": 5,
            "article": "2.10",
            "wording": "entro 5  giorni",
        },
        {
            "doc_id": "d",
            "concept": "empty",
            "normalized_value": None,
            "article": "1",
            "wording": "x",
        },
    ]
    lines = _fact_lines(
        facts, {"facts": [{"doc_id": "d", "concept": "extra", "wording": "testo"}]}
    )
    assert lines == {
        "d": ['- notice = 5 (art. 2.10): "entro 5 giorni"', '- extra: "testo"']
    }
    from types import SimpleNamespace

    chunk = SimpleNamespace(
        text="Accesso all'area clienti riservata del sito.",
        pages=(1,),
        heading_path="H",
    )
    corpus = SimpleNamespace(documents={"d": SimpleNamespace(chunks={"c": chunk})})
    raw = {
        "documents": [
            {
                "doc_id": "d",
                "status": "not_found",
                "answer": "",
                "points": [
                    {
                        "statement": "not_found",
                        "chunk_id": "c",
                        "quote": "Accesso all'area clienti riservata del sito",
                    }
                ],
            }
        ]
    }
    out = verify(
        raw,
        {"documents": [{"doc_id": "d", "status": "provision_found"}]},
        {"c": ("d", chunk.text)},
        corpus,
    )
    assert (
        out["documents"][0]["points"] == [] and out["documents"][0]["supported"] is True
    )


def test_run_max_eval_hybrid_reuses_rankings(tmp_path, monkeypatch):
    out, hyb = tmp_path / "max", tmp_path / "hybrid"
    mod = _script(monkeypatch, FakeOllama)
    ids = [
        "BIZ-HO-04",
        "BIZ-HD-03",
    ]  # rules recognise snow; moving house is outside the glossary
    assert (
        mod.main(
            ["--phase", "rank", "--out", str(out), "--device", "cpu", "--only", *ids]
        )
        == 0
    )
    assert (
        mod.main(
            [
                "--phase",
                "answer",
                "--mode",
                "hybrid",
                "--rankings",
                str(out / "rankings.json"),
                "--out",
                str(hyb),
                "--only",
                *ids,
            ]
        )
        == 0
    )
    rows = {
        json.loads(x)["question_id"]: x
        for x in (hyb / "all_results.jsonl").read_text().splitlines()
    }
    snow, move = json.loads(rows["BIZ-HO-04"]), json.loads(rows["BIZ-HD-03"])
    sel = lambda r: {
        d["selection"]
        for d in r["max"]["review_supplement"]["governing_provisions"]["documents"]
    }
    assert sel(snow) == {"rules"} and snow["ranking_seconds"] == 0.0
    assert sel(move) == {"neural"} and move["mode"] == "hybrid"
    summary = json.loads((hyb / "summary.json").read_text())
    assert (
        summary["mode"] == "hybrid"
        and summary["documents_chosen_by_neural_search"] == 2
    )
