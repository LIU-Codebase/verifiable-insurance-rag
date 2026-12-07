# Checkpoint B inference diagnostic and limited pilot

For the current backend experiment use the [Phase A Ollama notebook and runbook](phase_a.md). The Transformers procedure below documents the earlier diagnostic.

## What the failed run establishes

The first T4 run used PyTorch 2.14.1+cu130, CUDA 13.0, driver 580.82.07, Transformers 4.57.6, Accelerate 1.12.0 and BitsAndBytes 0.49.2. The recorded model revision matched the requested Qwen2.5-7B-Instruct revision. All 16 outputs failed validation. Twelve used all 768 tokens and four ended with token 151645. ID 0 accounted for 6,574 of 9,472 output tokens. Re-decoding the recorded IDs with the pinned tokenizer reproduced all 16 response strings exactly, including the exclamation marks. One Glasshouse response repeated a different token 734 times. The symptoms span simple synthetic and real-policy inputs. [First-run report](../../outputs/checkpoint-b/pass1/report.md)

The original notebook used a common pinned revision for model and tokenizer, a chat template with an assistant generation prompt, unpadded single-sequence CUDA inputs, an all-ones attention mask, eval mode and greedy decoding. It requested eager attention, NF4 double quantization and FP16 compute. It sliced off the prompt and removed only a terminal EOS from the response field. The pinned tokenizer's highest ID is 151664 and the model config has 152064 vocabulary rows. Its generation config lists 151645 and 151643 as stop IDs and 151643 as the pad ID. The original notebook passed the tokenizer's EOS ID as pad; its inputs contained no padding. [Pinned model files](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)

The recorded IDs establish degeneration during generation. The original run omitted plain-language probes, per-step logits, loaded-layer checks and a dense control. It cannot distinguish an FP16 numerical failure, a kernel or library incompatibility, finite but degenerate model predictions, or a failure specific to the schema prompts. A successful model load alone settles none of those questions. The original journal remains at the repository root and its imported audit remains under `outputs/checkpoint-b/pass1/`. The executed notebook is retained locally under `outputs/checkpoint-b/failed-notebook/executed.ipynb`.

## Run the diagnostic

1. Open [checkpoint_b.ipynb](checkpoint_b.ipynb) in VS Code. Use the official Google Colab extension. Select **Select Kernel → Colab → New Colab Server**, sign in, and select a fresh **T4 GPU Python** kernel. [Official extension guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
2. In the local Explorer, right-click **experiments/colab/checkpoint_b_input.zip → Upload to Colab**. Verify the remote file is `/content/checkpoint_b_input.zip`. If needed, regenerate the identical ZIP locally with `.venv/bin/python experiments/colab/checkpoint_b.py export`. The notebook checks the original manifest digest. Leave the old pending queue on your machine.
3. Leave `PROFILE = "baseline"` in the first code cell. Run the four code cells in order. Complete the private Drive mount prompt in the first cell. Colab provides CUDA PyTorch. The notebook installs the same pinned Transformers, Accelerate and BitsAndBytes versions as the failed run. Allow room for the original public model download (about 16 GB disk) and at least 8 GiB free GPU memory. Each run creates a uniquely named JSON under **My Drive/NavisioCheckpointB/diagnostic/**.
4. The baseline uses the original quantization, attention implementation, FP16, and greedy generation. It obtains the mask from the tokenizer's chat-template call, uses the tokenizer's pad ID and passes the model's EOS list explicitly. The journal records device and library information, the selected native BitsAndBytes library, quantized-layer count/dtypes, loading issues, checkpoint revision, tokenizer fingerprint and finite samples from weights and quantization scales. The logit observer checks the entire last-position output vector before token selection at every generation step. The stopping criterion observes logits and generated IDs without adjusting scores. A forward-hook check and per-token device synchronization add diagnostic timing overhead. [Qwen chat-template example](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
5. Inspect the English arithmetic, Italian days-in-a-week, numeric JSON and fictional radio-clause probes. Each has a 40-token cap. The notebook checkpoints raw text including terminal tokens, response text, output IDs, input/output lengths, repetition counts, finish reason, logit checks and time. Short periodic loops, concentrated repetition and nonfinite scores stop generation early. A conservative answer-format check may flag fluent unexpected phrasing; inspect its raw response before attributing a failure to the backend.
6. When **all four probes pass on the same 7B instance**, the final cell automatically attempts two Harbour batches, two Archive batches, and the Allianz 1.11.5 endorsement batch from the frozen Zurich–Allianz Q04 pair, in that order. This single real batch exercises an extension and its schedule gate. It cannot establish a full two-product comparison. The first generation-health failure or token ceiling stops the pilot. Successful calls and raw malformed responses remain in the journal. No further queue is executed.

### If the plain probes are corrupted

Use a **fresh kernel** for each comparison. Keep the same T4, software versions, frozen ZIP and cells. Inspect the actual runtime metadata across journals for changes introduced by Colab.

- Run once with `PROFILE = "nf4_compute_fp32"` to change only the BitsAndBytes compute dtype. The checkpoint, NF4 format, nested quantization, FP16 nonquantized modules, eager attention, prompts and generation settings stay fixed. A pass here after a reproducible baseline failure implicates the 4-bit computation path. It does not identify a particular faulty library.
- If both 7B smoke runs fail, run `PROFILE = "dense_control"` once. This uses pinned Qwen2.5-1.5B-Instruct in unquantized FP16 with the same template, prompts and greedy generation on T4. It runs only the four probes. Changing both model size and quantization makes this a broad control. A dense pass narrows the issue to differences specific to the 7B path; a dense failure warrants examining the shared runtime and raw logits.
- If the 7B probes pass and the pilot exhibits contractual errors, stop model tuning and document the specific proposed fact, governing passage and missed condition. Preserve all journals, including runs stopped by the gate. Review input length, generated text and stop reason for a length or conservative-format failure before changing configurations.

## Import and review

Download the new diagnostic JSON from Drive, save it locally as `outputs/checkpoint-b/diagnostic-results.json`, and run from the repository root

```bash
.venv/bin/python experiments/colab/checkpoint_b.py import-pilot \
  outputs/checkpoint-b/diagnostic-results.json \
  --out outputs/checkpoint-b/diagnostic-review
```

This works for smoke-only, interrupted and completed runs. Use a separate input filename and a new output directory per subsequent profile. Inspect `report.md` for the gate and recorded structural results. `audit.json` retains raw generations, per-step health summaries, the actual runtime profile, accepted facts and qualifiers, rejections and abstentions. Its top-level `config` is the frozen package configuration. The effective model and compute dtype are in `runtime[0]`. The importer checks the pilot request allowlist and uses the existing prompt, schema, source-span and literal-value validators. It emits no follow-up queue.

Use the [local review worksheet](review.md) to check the Harbour grant and election across its two batches, the manuscript schedule and instrument distractor in Archive, and the express schedule requirement on the Allianz extension. Record whether each accepted fact cites the proper governing span, preserves its material conditions, or associates a different property. Label a case unresolved if its facts or evidence do not establish the association. Further extraction requires an explicit decision after this review. Independent factual accuracy remains unscored.
