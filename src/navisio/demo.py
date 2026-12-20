"""Minimal demo page served at ``/`` by the API: pick policies, ask a question, read the report.

One self-contained HTML document (no external scripts or fonts) that only calls the public API endpoints, so it
doubles as a reference for a real front end.
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Navisio policy comparison</title>
<style>
  :root { --ink:#1d2433; --muted:#5b6475; --line:#d9dde5; --accent:#1f5fbf; --bg:#f6f7f9; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:var(--bg); }
  header { padding:18px 28px; background:#fff; border-bottom:1px solid var(--line); }
  header h1 { margin:0; font-size:20px; }
  header p { margin:4px 0 0; color:var(--muted); font-size:13px; }
  main { display:grid; grid-template-columns: 360px 1fr; gap:20px; padding:20px 28px; }
  section.panel { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px; }
  h2 { font-size:15px; margin:0 0 10px; }
  label { display:block; font-size:13px; color:var(--muted); margin:10px 0 4px; }
  .doc { display:flex; gap:8px; align-items:flex-start; padding:6px 0; border-bottom:1px solid #eef0f3; font-size:14px; }
  .doc small { color:var(--muted); display:block; }
  textarea, input[type=text], select { width:100%; padding:8px; border:1px solid var(--line); border-radius:6px; font:inherit; }
  textarea { min-height:96px; resize:vertical; }
  button { margin-top:12px; width:100%; padding:10px; border:0; border-radius:6px; background:var(--accent); color:#fff; font:inherit; font-weight:600; cursor:pointer; }
  button:disabled { background:#9aa7bd; cursor:wait; }
  .hint { font-size:12px; color:var(--muted); margin-top:6px; }
  .examples button { background:#eef2f9; color:var(--accent); font-weight:500; text-align:left; margin-top:6px; padding:6px 8px; font-size:13px; }
  #status { font-size:13px; color:var(--muted); margin:0 0 8px; min-height:20px; }
  #status.error { color:#b3261e; }
  iframe { width:100%; height:calc(100vh - 170px); border:1px solid var(--line); border-radius:8px; background:#fff; }
  details { margin-top:16px; }
  summary { cursor:pointer; font-weight:600; font-size:14px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } iframe { height:70vh; } }
</style>
</head>
<body>
<header>
  <h1>Navisio · insurance policy comparison</h1>
  <p>Answers come from the general policy terms only, with quotes and pages. The customer's policy schedule decides
  which optional guarantees apply. Review output, not advice.</p>
</header>
<main>
  <div>
    <section class="panel">
      <h2>1 · Policies</h2>
      <div id="docs">Loading…</div>
      <label for="question">2 · Question</label>
      <textarea id="question" placeholder="e.g. Is earthquake damage covered automatically?"></textarea>
      <div class="examples" id="examples"></div>
      <label for="mode">3 · Mode</label>
      <select id="mode"></select>
      <div class="hint" id="modehint"></div>
      <button id="run">Compare</button>
    </section>
    <section class="panel" id="upload" hidden>
      <details>
        <summary>Add a policy (PDF or parser JSON)</summary>
        <label for="file">File</label><input type="file" id="file" accept=".pdf,.json">
        <label for="insurer">Insurer</label><input type="text" id="insurer">
        <label for="product">Product</label><input type="text" id="product">
        <label for="edition">Edition</label><input type="text" id="edition" placeholder="e.g. Ed. 01/2026">
        <button id="add">Add policy</button>
        <div class="hint">Runs the knowledge-base pipeline; a 100-page PDF takes about half a minute.</div>
      </details>
    </section>
  </div>
  <div>
    <p id="status"></p>
    <iframe id="report" title="Comparison report"></iframe>
  </div>
</main>
<script>
const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "Is earthquake or flood damage covered automatically?",
  "Within how many days must a theft be reported, and must it also be reported to the police?",
  "Does liability cover extend to the USA and Canada during a trade fair?",
  "If snow makes the roof collapse, is the damage covered and under what conditions?"
];
const MODE_TEXT = {
  fast: "Rules only, about a second, runs on any CPU.",
  hybrid: "Rules where they recognise the topic, semantic search elsewhere, plus a model-written answer whose quotes are checked (about a minute on a GPU).",
  max: "Semantic search for every policy plus the model answer. Better on unusual topics, more often wrong elsewhere."
};
function status(text, error) { $("status").textContent = text; $("status").className = error ? "error" : ""; }
async function api(path, options) {
  const r = await fetch(path, options);
  if (!r.ok) {
    let detail = r.statusText;
    try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (e) {}
    throw new Error(detail);
  }
  return r;
}
async function loadDocs() {
  const docs = await (await api("/api/v1/documents")).json();
  $("docs").innerHTML = "";
  docs.forEach((d, i) => {
    const row = document.createElement("label");
    row.className = "doc";
    const box = document.createElement("input");
    box.type = "checkbox"; box.value = d.doc_id; box.checked = i < 2;
    const text = document.createElement("span");
    text.textContent = d.insurer + " · " + d.product;
    const small = document.createElement("small");
    small.textContent = d.edition + " · " + d.segments + " sections" + (d.has_pdf ? " · PDF" : "");
    text.appendChild(small);
    row.append(box, text);
    $("docs").appendChild(row);
  });
}
async function init() {
  EXAMPLES.forEach((q) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = q;
    b.onclick = () => { $("question").value = q; };
    $("examples").appendChild(b);
  });
  try {
    const h = await (await api("/api/v1/health")).json();
    (h.modes || ["fast"]).forEach((m) => {
      const o = document.createElement("option"); o.value = m; o.textContent = m; $("mode").appendChild(o);
    });
    if ((h.modes || []).includes("hybrid")) $("mode").value = "hybrid";
    $("modehint").textContent = MODE_TEXT[$("mode").value] || "";
    $("upload").hidden = !h.ingest;
    await loadDocs();
    status(h.documents + " policies loaded.");
  } catch (e) { status("Cannot reach the API: " + e.message, true); }
}
$("mode").onchange = () => { $("modehint").textContent = MODE_TEXT[$("mode").value] || ""; };
$("run").onclick = async () => {
  const documents = [...document.querySelectorAll("#docs input:checked")].map((b) => b.value);
  const question = $("question").value.trim();
  if (documents.length < 2) return status("Select at least two policies.", true);
  if (!question) return status("Type a question.", true);
  $("run").disabled = true;
  const t = performance.now();
  status("Comparing… (" + $("mode").value + " mode)");
  try {
    const r = await api("/api/v1/report?format=html", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, documents, mode: $("mode").value})
    });
    $("report").srcdoc = await r.text();
    status("Done in " + ((performance.now() - t) / 1000).toFixed(1) + " s.");
  } catch (e) { status("Error: " + e.message, true); }
  $("run").disabled = false;
};
$("add").onclick = async () => {
  const f = $("file").files[0];
  if (!f || !$("insurer").value || !$("product").value || !$("edition").value) return status("Choose a file and fill in insurer, product and edition.", true);
  const form = new FormData();
  form.append("file", f); ["insurer", "product", "edition"].forEach((k) => form.append(k, $(k).value));
  $("add").disabled = true; status("Adding " + f.name + "…");
  try {
    const j = await (await api("/api/v1/documents", {method: "POST", body: form})).json();
    await loadDocs();
    status("Added " + (j.doc_id || f.name) + ".");
  } catch (e) { status("Upload failed: " + e.message, true); }
  $("add").disabled = false;
};
init();
</script>
</body>
</html>
"""
