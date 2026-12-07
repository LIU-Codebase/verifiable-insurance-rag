# Five-case interpretation worksheet

Review the original passages before inspecting extractor outputs. Each case links its complete frozen input, including distractors, source IDs, headings and editions. The short quotations below identify the portions to inspect. The four synthetic expectations come from the [author’s provisional labels](../../eval/extraction/provisional_labels.json). The real-policy row is a draft reading of the frozen passages.

| Status | Meaning |
|---|---|
| `author_provisional` | Synthetic case author's expectation, available for diagnostic discussion. |
| `unverified` | Draft reading awaiting an independent decision. |
| `independently_reviewed` | A reviewer independent of the case author and extraction has checked the original evidence, documented corrections, and signed and dated the row. |

| Case and current status | Governing passage and expected fact | Material qualifications or evidence gaps to check |
|---|---|---|
| [Harbour](../../outputs/phase3b/cpu/harbour/input.json) · `author_provisional` | H, Blue pennant: “We meet the towboat invoice up to 700 crowns for each stranding inside the harbour wall.” | E, Elections: “only when the enrolment card bears a countersigned blue stamp.” Preserve the cap, per-stranding basis, location and activation gate. The supplied passages do not establish this member’s election. Check the cross-section association. |
| [Glasshouse](../../outputs/phase3b/cpu/glasshouse/input.json) · `author_provisional` | I, Frost: “Cold damage to seedlings is outside the fund. The restriction lifts for cuttings moved into the refuge before dusk.” | Keep the exception specific to cuttings, place and time. L, Lodging: “After a qualifying frost incident, shelter hire is payable for the first two nights only.” A qualifying incident is a prerequisite for the separate expense. |
| [Archive](../../outputs/phase3b/cpu/archive/input.json) · `author_provisional` | R, Trasferimenti: “Per ciascuna cassa di manoscritti affidata al corriere, la quota a carico del socio è quella iscritta nel foglio personale.” | Per crate, entrusted to the courier; the member’s personal sheet supplies the amount. O’s “40 scudi per viaggio” governs musical instruments. A manuscript amount requires more evidence. |
| [Observatory](../../outputs/phase3b/cpu/observatory/input.json) · `author_provisional` | F, Field kit: “Borrowed lenses travel under the promise in the island district only. Report disappearance by the second sunrise after discovery.” | Preserve the property, disappearance trigger, discovery anchor, and original sunrise-based deadline. The channel-crossing clause in S concerns survey poles. |
| [Zurich–Allianz Q04](../../outputs/phase3b/cpu/BIZ-DEV-04/input.json) · `unverified` | Zurich 1.13: “dalle ore 24 del 30° giorno successivo alla data di scadenza”. Allianz 1.1: “dalle ore 24 del 15° giorno dopo quello della scadenza”. Both passages specify subsequent missed payments and reinstatement at 24:00 on the day of payment. | Allianz 1.1 lists annual, half-yearly, four-monthly and quarterly frequencies. Allianz 1.11.5 extends the 15-day term to 30. Check its gate in the passage indexed under 1.10: “solo se espressamente richiamate in Scheda di Polizza”. With 20 full days elapsed and continued nonpayment, the draft reading is that Zurich is within its term; Allianz is suspended under its ordinary rule and within the extended term if applicable. Election and payment frequency require schedule evidence. Distinguish Zurich’s floating-goods adjustment and renewal terms from the ordinary instalment. |

Independent review record (leave the status above until the review has taken place):

| Case | Reviewer and date | Decision, corrections and evidence IDs |
|---|---|---|
| Harbour | | |
| Glasshouse | | |
| Archive | | |
| Observatory | | |
| Zurich–Allianz Q04 | | |

After review, use one copy of this scoring line per case and extractor. Link each finding to a fact ID or abstention, its evidence ID, and the reviewed expectation. Count correct expected facts out of the total expected, record each missing material qualification, incorrect clause/property association and unsupported claim, and identify justified or unjustified abstentions. Use “unassessed” for missing review or incomplete inference. Preserve the difference between an omitted expected fact and an incorrect claim.

| Case / extractor | Correct / expected facts | Missing qualifications | Wrong associations | Unsupported claims | Abstention findings / source IDs |
|---|---|---|---|---|---|
| | | | | | |

**Provisional diagnostic for the previous 0.5B run.** On Archive, the accepted manuscript fact lists both the manuscript passage and the instrument passage as supporting evidence. Its normalized amount is null. The reviewer should inspect the property association separately from whether an amount was invented. On Glasshouse, the single accepted fact cites the frost clause; there is no separate accepted shelter-hire fact. These observations identify review work and carry no accuracy score.

**Context available to the 7B model.** With Checkpoint A’s batching, Harbour’s grant and its election clause appear in separate requests, and Archive’s two asset classes appear in separate requests. Review the case-level collection of facts and abstentions and record whether a required relationship was visible within a single call.
