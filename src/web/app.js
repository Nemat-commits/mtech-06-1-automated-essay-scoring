const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const esc = (s) => String(s ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const charts = {};

async function api(url, opts = {}) {
  const r = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await r.json().catch(() => ({}));
  return { ok: r.ok, status: r.status, data };
}

$$(".tab").forEach((btn) => btn.addEventListener("click", () => {
  $$(".tab").forEach((b) => b.classList.toggle("active", b === btn));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
}));

async function scoreText(text) {
  const err = $("#scoreError"), resBox = $("#scoreResults");
  err.classList.add("hidden"); resBox.classList.add("hidden");
  const r = await api("/api/v1/score", { method: "POST", body: JSON.stringify({ text, persist: false }) });
  if (!r.ok) {
    err.classList.remove("hidden");
    err.innerHTML = `<strong>HTTP ${r.status} — ${esc(r.data.error_code)}</strong>: ${esc(r.data.message)}<pre>${esc(JSON.stringify(r.data, null, 2))}</pre>`;
    return;
  }
  resBox.classList.remove("hidden");
  $("#scoreGrid").innerHTML = Object.entries(r.data.scores).map(([d, v]) => `<div class="score-tile"><span>${esc(d)}</span><strong>${Number(v).toFixed(2)}</strong></div>`).join("");
  const rows = Object.entries(r.data.evidence).map(([d, sents]) => `<tr><td><strong>${esc(d)}</strong></td><td>${sents.map((s) => `${esc(s.sentence)} (<em>&Delta;=${s.contribution}</em>)`).join("<br>")}</td></tr>`).join("");
  $("#evidenceBox").innerHTML = `<table><thead><tr><th>Dimension</th><th>Top Evidence Sentences</th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function loadReport() {
  const h = await api("/api/v1/health");
  $("#pillModel").textContent = h.ok && h.data.model_version ? `Model: ${h.data.model_version}` : "Model: untrained";
  const r = await api("/api/v1/reports/latest");
  if (!r.ok) return;
  const ag = r.data.agreement, fa = r.data.fairness, ad = r.data.adversarial;
  $("#agreeSummary").innerHTML = `<strong>${esc(r.data.model_version)}</strong> (${esc(r.data.backbone)}) · Macro QWK = <strong>${ag.macro_qwk}</strong> · Macro Within ±1.0 = <strong>${(ag.macro_within_1_point*100).toFixed(1)}%</strong> · test n=${r.data.test_count}`;
  const dims = Object.keys(ag.per_dimension);
  $("#agreeTable tbody").innerHTML = dims.map((d) => {
    const x = ag.per_dimension[d];
    return `<tr><td><strong>${esc(d)}</strong></td><td>${x.qwk}</td><td>${(x.within_1_point*100).toFixed(1)}%</td><td>${(x.within_0_5_point*100).toFixed(1)}%</td><td>${x.mae}</td><td>${x.rmse}</td><td>${x.n}</td></tr>`;
  }).join("");

  const probe = fa.counterfactual_surface_probe || fa.counterfactual_dialect_probe || {};
  $("#fairnessBox").innerHTML = `<strong>Reference:</strong> ${esc(fa.reference_profile)} · <strong>Bootstrap resamples:</strong> ${fa.bootstrap_resamples}<br><strong>Counterfactual Surface-Feature Probe (4 regex edits, n=${probe.n_pairs ?? 0}):</strong> overall mean &Delta; = <strong>${probe.overall_mean_delta ?? "n/a"}</strong>`;

  if (typeof Chart === "undefined") return;
  if (charts.qwk) charts.qwk.destroy();
  charts.qwk = new Chart($("#qwkChart"), {
    type: "bar",
    data: { labels: dims, datasets: [{ label: "QWK", data: dims.map((d) => ag.per_dimension[d].qwk), backgroundColor: "#4a3f78" }, { label: "Within ±1.0", data: dims.map((d) => ag.per_dimension[d].within_1_point), backgroundColor: "#1d5c4b" }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } },
  });
  const profs = Object.keys(fa.gaps_vs_reference);
  if (profs.length) {
    if (charts.fair) charts.fair.destroy();
    charts.fair = new Chart($("#fairChart"), {
      type: "bar",
      data: { labels: dims, datasets: [{ label: `${profs[0]} − ${fa.reference_profile}`, data: dims.map((d) => fa.gaps_vs_reference[profs[0]][d].gap), backgroundColor: "#c47d18" }] },
      options: { responsive: true, maintainAspectRatio: false },
    });
  }
  const modes = Object.keys(ad.summary_by_mode);
  if (charts.adv) charts.adv.destroy();
  charts.adv = new Chart($("#advChart"), {
    type: "bar",
    data: { labels: modes, datasets: [{ label: "Mean Δ", data: modes.map((m) => ad.summary_by_mode[m].mean_delta_overall), backgroundColor: "#1d5c4b" }, { label: "Max Δ", data: modes.map((m) => ad.summary_by_mode[m].max_delta_overall), backgroundColor: "#c47d18" }] },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

$("#btnScore").addEventListener("click", () => scoreText($("#essayInput").value));
$("#btnTestShortFail").addEventListener("click", () => scoreText("Good essay here."));
$("#btnRunAdv").addEventListener("click", async () => {
  const r = await api("/api/v1/adversarial/check", { method: "POST", body: JSON.stringify({ text: $("#essayInput").value, tolerance: 0.25 }) });
  $("#advBox").textContent = r.ok ? JSON.stringify(r.data.summary_by_mode, null, 2) : `HTTP ${r.status}: ${r.data.message}`;
});
loadReport();
