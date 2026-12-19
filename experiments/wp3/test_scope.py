from dataclasses import replace
from types import SimpleNamespace

import pytest

from experiments.wp3.scope import continuations, territory
from navisio.facts import validate_fact
from navisio.models import Chunk, Evidence


def passage(text, section="RCT", heading="Validità territoriale"):
    return Evidence(
        "ev",
        "opal",
        "first",
        "seg",
        section + " > " + heading,
        (42,),
        (),
        text,
        0,
        len(text),
        "edition",
        "11.8",
        section,
        provenance="provenance_verified",
    )


def test_activity_and_separate_benefit():
    e = passage(
        "La garanzia vale per i danni in tutto il mondo, esclusi E.A.U. e Perù. "
        "Limitatamente alle seguenti attività vale nel mondo intero: riparazioni presso fiere purché autorizzate. "
        "Qualora sia presente nella Scheda di Polizza la garanzia aggiuntiva Trasporto, si applica uno scoperto."
    )
    base, activity = territory(e, ["RCT"])
    assert base.normalized_value == "tutto il mondo, esclusi E.A.U. e Perù"
    assert activity.wording.endswith("purché autorizzate.")
    assert not list(territory(e, ["RCP"]))
    for f in (base, activity):
        validate_fact(f, {"ev": e})
        assert f.review_status == "needs_review"
        assert f.customer_applicability == "unknown"
    with pytest.raises(ValueError):
        validate_fact(replace(activity, wording="altered"), {"ev": e})


def test_separate_embedded_export_branches():
    e = passage(
        "(esportazione indiretta in Scheda di Polizza) Art. 11.9 - Validità territoriale "
        "La garanzia vale per i prodotti consegnati nei territori di qualsiasi paese (esclusi Cile e Malta).\n"
        "(esportazione diretta) Art. 12 - Validità territoriale "
        "La garanzia vale per i prodotti in qualsiasi paese. Sono esclusi i risarcimenti punitivi.\n"
        "Art. 13 - Spese di trasporto.",
        "RCP",
        "Altre regole",
    )
    indirect, direct = territory(e, ["RCP"])
    assert indirect.subclause == "11.9" and indirect.article == "11.8"
    assert "indirect export" in indirect.concept and "Cile" in indirect.concept
    assert (
        indirect.applicability == "schedule_required"
        and "Art. 12" not in indirect.wording
    )
    assert direct.subclause == "12" and direct.concept == "RCP · direct export"
    assert not direct.normalized_value and "trasporto" not in direct.wording
    for f in (indirect, direct):
        validate_fact(f, {"ev": e})


@pytest.mark.parametrize(
    "gate",
    [
        "non è prevista esportazione indiretta",
        "esportazione diretta o esportazione indiretta",
        "altro",
    ],
)
def test_abstain_on_ambiguous_gate(gate):
    e = passage(
        f"({gate}) Art. 3 - Validità territoriale La copertura vale per i prodotti in qualsiasi paese.",
        "RCP",
    )
    assert not list(territory(e, ["RCP"]))


def test_unrelated_exclusions_and_negative_grant():
    text = "La garanzia vale per i danni in tutto il mondo, esclusi i guasti ai motori."
    (f,) = territory(passage(text), ["RCT"])
    assert "excluded territory" not in f.concept and not f.normalized_value
    assert not list(territory(passage(text.replace("vale", "non vale")), ["RCT"]))


def test_bounded_context():
    e = passage("Aree tecniche", "Incendio", "Esclusioni")

    def chunk(key, text):
        return Chunk(key, "seg", "opal", e.heading_path, text, (42,), ())

    a = chunk("a", "Software di gestione delle turbine.")
    b = chunk("b", "Sono tuttavia compresi i danni indicati ai precedenti punti.")
    rows = [
        b,
        replace(a, logical_segment_id="seg2"),
        replace(a, heading_path="Altra sezione"),
        chunk("foreign", "Art. 88 - Software navale."),
        a,
        replace(b, chunk_id="c"),
        replace(a, chunk_id="d"),
    ]
    doc = SimpleNamespace(chunks={str(i): row for i, row in enumerate(rows)})
    assert [c.chunk_id for c, _ in continuations(doc, [e], "lost data")] == ["a", "c"]
    assert not list(continuations(doc, [e], "outdoor theft"))


def test_non_direct_is_not_indirect():
    e = passage(
        "(Il contraente non svolga un'esportazione diretta in Scheda di Polizza) "
        "Art. 21 - Validità territoriale La copertura vale per i prodotti in qualsiasi paese.",
        "RCP",
    )
    (branch,) = territory(e, ["RCP"])
    assert "no direct export" in branch.concept
    assert "indirect" not in branch.concept
    assert branch.customer_applicability == "unknown"


def test_outdoor_context_does_not_create_purchase():
    e = passage("Rischi", "Furto", "Esclusioni")
    outside = Chunk(
        "next", "seg", "opal", e.heading_path, "m) ai beni allo scoperto;", (43,), ()
    )
    gate = replace(outside, chunk_id="end", text="Garanzie aggiuntive opzionali")
    doc = SimpleNamespace(chunks={"next": outside, "end": gate})
    assert list(continuations(doc, [e], "furto allo scoperto")) == [
        (outside, e),
        (gate, e),
    ]
    assert not list(continuations(doc, [e], "furto in deposito"))
    assert not list(territory(e, ["RCT", "RCP"]))
