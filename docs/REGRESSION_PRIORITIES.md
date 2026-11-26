# Regression targets for the comparison engine

Use these as **general behavioral invariants** with small synthetic test documents. Don't hard-code real policy outputs or benchmark answers.

| Topic | Required behavior |
| --- | --- |
| Optionality | A six-hour notification rule for refrigerated goods must carry an optional-activation condition, not be described as unconditional. |
| Grace-period derogation | Compare basic 15-day and optional 30-day premium grace periods; do not claim an unconditional 30-day grace period. |
| Territorial scope | Liability for ordinary business activity (RCT) and product liability (RCP) are separate sections, with distinct territorial logic. |
| Exceptions | Search for narrowly carved-out exceptions before declaring blanket outdoor theft exclusion. |
| Cyber / assistance | Do not infer commercial data-value property indemnity from data-recovery assistance. |
| Contradictions | When document summary and conditions disagree on a limit (€100k vs €200k example), preserve both clauses and mark conflict. |
| Calculations | For a supplied €1,200 annual premium with documented 2%, 3%, 4% installment loadings: totals €1,224, €1,236, €1,248; use Decimal and preserve what is total annual vs each installment. |
| Unknown schedules | Policy schedule activation, deductible, limit and location value cannot be invented from general product terms. |
| Evidence quality | Exact textual provenance ≠ semantic correctness. Labels should not overstate what checks were performed. |

**Benchmark cautions:** Navisio's development answers were detailed; the preliminary coverage estimate is 38.5/40 selected checks, not accuracy. Q04's draft ground truth omitted the Allianz optional 30-day grace-period extension; Q06's RCP caveat might be stricter than the actual question, and Q08's general catastrophe statement needs narrow document scope. Don't encode unreviewed reference answers as ground truth in software.
