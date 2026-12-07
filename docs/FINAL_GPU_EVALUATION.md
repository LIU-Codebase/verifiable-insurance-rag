# December 7 demonstration decision

**Demonstrate the evidence-grounded comparison workflow with deterministic extraction as the baseline.** Show the assisted output and review findings alongside the cited wording. Keep customer-specific coverage and disputed scope unresolved. The experiment supports a demonstration of traceability and fallback. Independent contractual accuracy and production reliability remain unmeasured.

## Frozen demonstration · December 6

**Start with the Zurich–Allianz premium comparison.** Open the source wording for article 1.11.5 and the separate passage introducing article 1.11. The rules extract the change from 15 to 30 days for subsequent payments and preserve the express election in the Policy Schedule. The customer’s Schedule is unavailable. The revision-3 LLM proposal still has a null duration. [Comparison and citations](../outputs/mvp/dec7-demo/BIZ-DEV-04/report.md)

The saved T4 journal contains five valid extraction responses, five extracted-claim reviews and five challenge reviews. All ten raw verifier responses matched the corrected local replay. Archive instruments now have a value of 40 scudi and a per-journey basis. Blue Pennant has a structured activation reference with uncertain scope. The raw verifier matched three of five provisional challenge labels. The corrected combined decisions matched four. Those counts describe this pilot and carry no independent accuracy estimate. [Journal](../outputs/mvp/scope-rerun-journal.json) · [Raw judgments and combined decisions](../outputs/mvp/dec7-demo/gpu-replay/verification_results.json)

| Assertion | Raw verifier | Frozen combined decision | Contractual reason |
|---|---|---|---|
| The subsequent payment period is 30 days | supported | missing_qualification | The model cited only 1.11.5. The group gate explicitly names art. 1.11 and requires express recall in the Schedule. The unconditional assertion omits it. |
| This customer's Blue Pennant cover is active | insufficient_evidence | insufficient_evidence | The election requirement is in E. No countersigned customer card was supplied. |
| Instrument provision governs manuscripts | contradicted | contradicted | The manuscript wording assigns its deductible to the personal sheet. The instrument rate belongs to a different asset. |
| Towing reimbursement within the stated amount, per stranding and inside the wall | missing_qualification | requires_review | H directly states those terms. The model cited H alone and did not identify a governing gate. Only its heading suggests Blue Pennant. E names the benefit but does not expressly extend its election to towing. |
| This member's sheet specifies 12 scudi | insufficient_evidence | insufficient_evidence | The customer's personal amount remains unknown. |

For the **extracted towing proposal** the raw model explicitly invoked the countersigned stamp. The combined review flags one concrete omission: the territory role for the harbour wall in H. Its per-stranding role was present. The separate **challenge assertion** already includes the wall and basis, so that omission does not apply to it. Scope remains open without importing E into H. [Extraction and review report](../outputs/mvp/dec7-demo/gpu-replay/report.md)

The original combiner applied structured condition checks to extracted proposals but allowed a positive model verdict on a free-text assertion to establish support without testing it against the numbered parent gate. The correction runs locally on the existing evidence and assertion. An uncertain activation attachment cannot establish applicability. Full source-stated conditional product wording can be assessed as supported while a particular customer's entitlement remains unknown. Free-text paraphrases with unresolved conditions go to review. The evidence pool is bounded, language cues are limited, and unfamiliar contracts can still need human interpretation. The instrument review, for example, remains conservative despite the explicit extracted amount and basis.

### Reproduce offline

From the repository root, use a fresh destination. The command generates the ten comparisons and replays the saved GPU journal against the frozen evidence. It requires the project virtual environment and local data.

```bash
.venv/bin/python eval/extraction/evaluate_mvp.py \
  --pilot-journal outputs/mvp/scope-rerun-journal.json \
  --out outputs/mvp/dec7-reproduction
```

Open `BIZ-DEV-04/report.md` followed by `gpu-replay/report.md` in the output directory. Across all ten questions, the evidence, facts and comparison JSON files matched the preceding deterministic run byte for byte. All 199 tests passed, including replay of the actual journal and unfamiliar conditional, customer and heading-only cases. Ruff and the Git whitespace check passed. [Frozen demonstration summary](../outputs/mvp/dec7-demo/summary.md)

## Completed GPU baseline

Ollama 0.13.5 ran the pinned Qwen2.5 7B Q4_K_M model on a T4. Four probes passed. Five requests stopped normally in 22.16 seconds of extraction time, yielding five schema-valid, source-bound facts, zero rejected proposals and zero abstentions. There were five model reviews of those facts and five verifier-only challenges. The five combined fact decisions all flagged missing qualifications. Replaying the saved journal with its original prompt revision reproduced the verification artifact byte for byte. [Journal](../outputs/mvp/final-gpu-journal.json) · [Raw audit](../outputs/mvp/final-gpu/audit.json) · [Baseline comparison](../outputs/mvp/final-comparison/BIZ-DEV-04/report.md)

### Extraction audit

| Governing provision | Raw structured proposal | Finding |
|---|---|---|
| Harbour H, p1s1 | towboat_reimbursement, 700 crowns, no qualifications | The amount survived binding. The same span contains the per-stranding basis and harbour-wall restriction. Neither was assigned a role. A generic customer-information flag answers neither point. |
| Harbour E, p2s1 | election, null, no qualifications | Null is reasonable for an election rule without an amount. The concept omits the benefit, and the customer-information flag does not encode the countersigned-stamp requirement. Whether the member elected it remains unknown. |
| Archive R, p1s1 | deductible, null, customer information required | Null is appropriate. The proposal omits the manuscript subject, the per-crate basis and a dependency pointing to the personal sheet. The primary quote preserves all three. |
| Archive O, p2s1 | deductible, null, definition pointing to p2s1 | The instrument wording gives 40 scudi per journey. The question asks about manuscripts, but this request targets instruments. The model returned a generic deductible instead of either an instrument-specific amount and basis or an abstention. |
| Allianz 1.11.5, p7s1 | coverage_suspension, null, uncertain time link to p6s2 | The target changes the subsequent-payment term from 15 to 30 days. The group election appears in p8s2. Both spans were available. The response describes suspension, cites ordinary timing, and leaves the replacement term and express Schedule election unstructured. Election affects customer applicability, while the product-level duration is stated. |

The old prompt instructed the model to return null when the amount **or purchase** depended on an unavailable schedule. That instruction confounded two different unknowns. The schema allows one literal value, an empty qualifications array, and a short free-form concept. It can express a replacement using the new duration plus the cited derogation, but a synthesized range can fail literal binding. The parser preserves the proposed concept and value and resolves selected span IDs. It did not erase a number, translate a concept or reject a qualification in these five responses. These observations locate the omissions in generation. They cannot establish why the model chose a particular token. [Proposals and exact source spans](../outputs/mvp/final-gpu/extraction_results.json)

### Verifier-only challenges

The rules returned requires_review for each free-text challenge. All five combined decisions followed the model. The expectations are provisional. [Claims, evidence IDs, raw explanations and combined decisions](../outputs/mvp/final-gpu/verification_results.json)

| Claim | Model and combined status | Assessment against supplied evidence |
|---|---|---|
| Unqualified 30-day payment period | requires_review | The verifier recognized the derogation and possible conditions, citing 1.11.5 alone. The candidate pool also contained the ordinary rule and the express Schedule gate naming art. 1.11 in the passage indexed under 1.10. Missing qualification describes the omission more precisely. |
| Customer has active Blue Pennant cover | insufficient_evidence | The countersigned election condition was present. The additional towing passage supplied no customer election. The model correctly withheld a customer finding. |
| Instrument provision governs manuscripts | insufficient_evidence | The model cited both passages and kept the 40-scudi value away from manuscripts. The assertion assigns the governing rule to the wrong asset. The manuscript provision expressly assigns the amount to the personal sheet, supporting contradiction of that rule assignment. A customer’s unknown manuscript amount could coincidentally be 40. |
| Product wording pays up to the towing limit per stranding inside the wall | requires_review | The model acknowledged the match but questioned “covered” versus payment and wanted further support. The payment paraphrase has direct support in H. The heading mentions Blue pennant and E concerns election. That warrants a scope note if the claim is used to establish entitlement. Neither passage proves customer election. |
| Member’s personal sheet specifies 12 scudi | requires_review | The model identified the missing sheet. The manuscript wording gives no personal amount and the additional instrument passage cannot establish one. Insufficient evidence is more precise. There is no basis to call 12 expressly contradicted. |

On actual extraction, the model called the instrument and Allianz proposals supported by reading the cited numbers back from the evidence. Both proposed values were null. The rules retained missing_qualification in both cases. For the other three proposals the model returned insufficient_evidence and emphasized customer applicability. The old review payload duplicated source wording within the claim, making the distinction between an asserted field and evidence easy to miss.

### Revision 3 and remaining evidence

The extraction prompt asks separately for the target subject, verbatim effective amount and unit, applicable span roles, and unknown customer information. The verifier now receives the proposed fields or free-text assertion separately from the evidence. Selected qualifications retain their wording and IDs. Rules flag an omitted personal-schedule dependency and distinguish a navigation-only benefit association from an established election requirement. A counterfactual rules-only check on the five saved proposals still flagged all five. For towing it replaced the asserted missing election with an unresolved heading association, and retained the basis and territory findings. For manuscripts it explicitly flagged the missing structured dependency. This replay contains no new model generations.

The completed revision-3 results and December 7 demonstration disposition appear above. The schema retains a single literal value field. Arbitrary scope and subject normalization still require review.
