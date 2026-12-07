# Controlled extraction pilot

| Case | Extractor | Valid / calls | Facts | Fact rejections | Abstentions | Seconds |
|---|---|---:|---:|---:|---:|---:|
| harbour | Deterministic | n/a | 0 | n/a | n/a | 0.0010 |
| harbour | 0.5B whole_product | 1/1 | 1 | 0 | 1 | 7.47 |
| harbour | 7B | pending | — | — | — | — |
| glasshouse | Deterministic | n/a | 0 | n/a | n/a | 0.0001 |
| glasshouse | 0.5B whole_product | 1/1 | 1 | 0 | 0 | 5.65 |
| glasshouse | 7B | pending | — | — | — | — |
| archive | Deterministic | n/a | 0 | n/a | n/a | 0.0001 |
| archive | 0.5B whole_product | 1/1 | 1 | 0 | 0 | 6.62 |
| archive | 7B | pending | — | — | — | — |
| observatory | Deterministic | n/a | 0 | n/a | n/a | 0.0001 |
| observatory | 0.5B whole_product | 1/1 | 1 | 0 | 0 | 5.20 |
| observatory | 7B | pending | — | — | — | — |
| BIZ-DEV-04 | Deterministic | n/a | 6 | n/a | n/a | 0.0026 |
| BIZ-DEV-04 | 0.5B bounded | 16/16 | 0 | 30 | 13 | 410.95 |
| BIZ-DEV-04 | 7B | pending | — | — | — | — |

Fact rejection reasons across attempts

- 0.5B: 30 × Value missing as a complete expression in governing quotation

Counts use structurally accepted facts and abstentions. Invalid whole replies are recorded separately in the audit. Synthetic CPU runs used whole-product requests; the real CPU pair used bounded requests with constrained decoding. GPU decoding requests JSON through the prompt. CPU times use prior provider timings; GPU times cover templating and generation, including device synchronization on token readback. Model loading is recorded separately.

Independent interpretation review is pending for all three extractors. Correct interpretations, missing material qualifications, incorrect clause/property associations and unsupported claims are unscored. Review instructions are in experiments/colab/README.md.
