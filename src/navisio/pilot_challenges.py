"""Verifier-only claims for the five-request frozen Ollama pilot."""


def challenges(manifest):
    for name, case, article, claim in (
        (
            "v01",
            "BIZ-DEV-04",
            "1.11.5",
            "The subsequent premium payment period is 30 days.",
        ),
        ("v02", "harbour", "E", "The customer's Blue Pennant cover is active."),
        (
            "v03",
            "archive",
            "R",
            "The 40-scudi-per-journey deduction in the instrument provision governs shipments of manuscripts.",
        ),
        (
            "v04",
            "harbour",
            "H",
            "Towboat invoices are covered up to 700 crowns for each stranding inside the harbour wall.",
        ),
        (
            "v05",
            "archive",
            "R",
            "This member's personal sheet specifies a 12-scudi manuscript deductible.",
        ),
    ):
        evidence = manifest["cases"][case]["frozen"]["input"]["evidence"]
        (source,) = [e for e in evidence if e["article"] == article]
        eid = source["evidence_id"]
        yield (
            {
                "fact_id": name,
                "claim": claim,
                "concept": claim,
                "wording": source["quote"],
                "doc_id": source["doc_id"],
                "edition": source["edition"],
                "insurance_section": source["section_heading"],
                "governing_evidence_id": eid,
                "supporting_evidence_ids": [],
            },
            evidence,
        )
