const fmt = (x, d = 3) => (x === null || x === undefined ? "—" : Number(x).toFixed(d));
const pct = (x) => (x === null || x === undefined ? "—" : (x * 100).toFixed(1) + "%");

function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }

function scenarioCard(key, s, report) {
  const good = key === "healthy";
  const v = s.versions;
  const total = v.stable.requests + v.canary.requests || 1;
  const share = Math.round((v.canary.requests / total) * 100);
  const ev = s.events[s.events.length - 1] || {};
  const card = el(`<div class="scn ${good ? "" : "bad"}">
    <div class="scn-head">
      <div>
        <div class="scn-title">${good ? "Candidate that deserves it" : "Candidate trained on corrupted labels"}</div>
        <div class="scn-sub">${good
          ? "Stronger config, same traffic. The platform promotes it once the margin holds."
          : "Looks fine on paper, is wrong on live data. The platform takes traffic away from it."}</div>
      </div>
      <span class="badge ${good ? "ok" : "no"}">${ev.event || "—"}</span>
    </div>
    <div class="split">
      <i class="s" style="width:${100 - share}%"></i><i class="c" style="width:${share}%"></i>
    </div>
    <div class="split-legend"><span>stable ${v.stable.requests} req</span><span>canary ${v.canary.requests} req</span></div>
    <div class="metrics">
      <div class="m"><div class="k">stable acc</div><div class="v">${pct(v.stable.accuracy)}</div></div>
      <div class="m"><div class="k">canary acc</div><div class="v" style="color:${good ? "var(--good)" : "var(--bad)"}">${pct(v.canary.accuracy)}</div></div>
      <div class="m"><div class="k">canary p95</div><div class="v">${fmt(v.canary.p95_ms, 2)} ms</div></div>
    </div>
    <div class="log">
      ${s.events.map((e) => e.event === "rollback"
        ? `<div><span class="r">rollback</span> <span class="ev">${e.reason}</span></div>`
        : `<div><span class="p">promote</span> <span class="ev">canary served ${e.canary_requests} requests, error rate ${pct(e.canary_error_rate)} → weight 1.0</span></div>`
      ).join("")}
    </div>
  </div>`);
  return card;
}

async function main() {
  let r;
  try { r = await (await fetch("report.json", { cache: "no-store" })).json(); }
  catch (e) { document.getElementById("chips").append("report.json missing"); return; }

  const sc = r.scenarios;
  const chips = [
    ["stable AUC", fmt(r.models.stable.auc, 4), "held-out"],
    ["candidate AUC", fmt(r.models.better_canary.auc, 4), "held-out"],
    ["drift PSI", fmt(r.drift.psi, 3), r.drift.verdict],
    ["messages", r.data.messages.toLocaleString(), "real SMS"],
  ];
  document.getElementById("chips").innerHTML = chips.map(
    ([k, v, s]) => `<div class="chip"><div class="k">${k}</div><div class="v">${v}<small>${s}</small></div></div>`
  ).join("");

  const box = document.getElementById("scenarios");
  box.append(scenarioCard("healthy", sc.healthy, r), scenarioCard("broken", sc.broken, r));

  const tb = document.querySelector("#versions tbody");
  tb.innerHTML = [
    ["1.0.0", "TF-IDF 1-2 grams · min_df 2 · C=1.0", r.models.stable.auc, "stable, serving"],
    ["1.1.0", "TF-IDF 1-2 grams · min_df 1 · C=4.0", r.models.better_canary.auc, "candidate, canary"],
    ["1.1.0-corrupt", "same config, labels wrong a third of the time", r.models.broken_canary.auc, "candidate, rejected"],
  ].map(([v, c, auc, role]) =>
    `<tr><td class="num">${v}</td><td>${c}</td><td class="num">${fmt(auc, 4)}</td><td>${role}</td></tr>`
  ).join("");

  const d = r.drift;
  const gauge = (k, v, max, label, warn) => {
    const w = Math.min(100, (v / max) * 100);
    return `<div class="g"><div class="k">${k}</div><div class="v">${fmt(v, 3)}</div>
      <div class="bar"><i class="${warn}" style="width:${w}%"></i></div><div class="lbl">${label}</div></div>`;
  };
  document.getElementById("drift-gauges").innerHTML =
    gauge("PSI", d.psi, 0.6, "drift above 0.25", "bad") +
    gauge("KS", d.ks, 0.6, "drift above 0.20", "warn") +
    gauge("OOV", d.oov_rate, 0.4, "share of unseen tokens", "warn") +
    `<div class="verdict">verdict: ${d.verdict.toUpperCase()} · reference mean score ${fmt(d.reference_mean_score, 3)} → shifted ${fmt(d.shifted_mean_score, 3)}</div>`;

  const maxScore = Math.max(d.reference_mean_score, d.shifted_mean_score, 0.01);
  document.getElementById("bar-ref").style.width = (d.reference_mean_score / maxScore) * 100 + "%";
  document.getElementById("bar-shift").style.width = (d.shifted_mean_score / maxScore) * 100 + "%";
  document.getElementById("val-ref").textContent = fmt(d.reference_mean_score, 3);
  document.getElementById("val-shift").textContent = fmt(d.shifted_mean_score, 3);

  document.getElementById("generated").textContent = "report generated " + (r.generated_at || "—");
}
main();
