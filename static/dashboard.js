const $ = (s) => document.querySelector(s);
const pct = (x) => (x * 100).toFixed(1) + "%";

async function load() {
  const d = await (await fetch("/findings.json")).json();

  $("#title").textContent = "📊 " + d.title;
  $("#subtitle").textContent = d.subtitle;
  $("#verdict").textContent = d.verdict;

  // 1. Performance bars (accuracy), scaled 50–70% for contrast
  $("#perf-sample").textContent = "· " + d.performance.sample;
  const lo = 0.45, hi = 0.70;
  $("#perf").innerHTML = d.performance.rows.map((r) => {
    const w = Math.max(2, ((r.acc - lo) / (hi - lo)) * 100);
    const cls = r.name.startsWith("Our") ? "pos" : r.name.startsWith("Coin") ? "neg" : "";
    const color = cls ? "" : "background:var(--muted)";
    return `<div class="barrow"><span class="nm">${r.name}</span>
      <span class="track"><span class="fill ${cls}" style="width:${w}%;${color}"></span></span>
      <span class="val">${pct(r.acc)} · ${r.logloss}</span></div>`;
  }).join("");

  // 2. Calibration
  const c = d.calibration;
  $("#cal-ece").textContent = c.ece.toFixed(3);
  const pass = c.spiegelhalter_p > 0.05 && c.hosmer_lemeshow_p > 0.05;
  $("#cal-tests").innerHTML = pass
    ? `<span class="good-txt">BOTH PASS ✓</span>`
    : `<span class="bad-txt">fails</span>`;
  $("#cal-tests").style.fontSize = "1.1rem";
  $("#cal-verdict").textContent = c.verdict;
  $("#cal-plot").innerHTML = reliability(c.curve);

  // 3. Predictors
  const maxz = Math.max(...d.predictors.map((p) => Math.abs(p.z)));
  $("#predictors").innerHTML = d.predictors.map((p) => {
    const w = (Math.abs(p.z) / maxz) * 100;
    const cls = p.dir === "+" ? "pos" : "neg";
    return `<div class="barrow"><span class="nm">${p.name} <span class="note">${p.note}</span></span>
      <span class="track"><span class="fill ${cls}" style="width:${w}%"></span></span>
      <span class="val">z=${p.z}</span></div>`;
  }).join("");
  $("#not-pred").innerHTML = d.not_predictive.map((n) => `<span class="pill">${n}</span>`).join("");

  // 4. Market
  const m = d.market;
  $("#market-rows").innerHTML = `
    <tr><td>Coin flip</td><td class="num">0.693</td><td class="num">50.0%</td></tr>
    <tr><td><strong>Our model</strong></td><td class="num">${m.model_logloss}</td><td class="num">${pct(m.model_acc)}</td></tr>
    <tr><td><strong>Closing line</strong></td><td class="num good-txt">${m.market_logloss}</td><td class="num good-txt">${pct(m.market_acc)}</td></tr>`;
  $("#market-verdict").innerHTML = `<span class="bad-txt">✗ Does not beat the market</span> — ${m.verdict} (Diebold–Mariano t=${m.dm_t}, p<0.001).`;
  $("#roi-verdict").innerHTML = `<span class="bad-txt">No edge.</span> ${d.roi.verdict}`;

  // 5. Demo
  $("#demo-record").textContent = d.demo.record;
  $("#demo-event").textContent = d.demo.event + " · " + d.demo.date;
  $("#demo-highlights").innerHTML = d.demo.highlights.map((h) => `<div class="demo-item">${h}</div>`).join("");

  // 6. Limits
  $("#limits").innerHTML = Object.values(d.limits).map((t) => `<p class="note">• ${t}</p>`).join("");
  $("#edges").innerHTML = d.edges_untested.map((e) => `<span class="pill">${e}</span>`).join("");
}

// Reliability diagram: predicted (x) vs actual (y), should track the diagonal.
function reliability(curve) {
  const S = 200, pad = 24;
  const X = (v) => pad + v * (S - 2 * pad);
  const Y = (v) => S - pad - v * (S - 2 * pad);
  const pts = curve.map((p) => `<circle cx="${X(p.pred)}" cy="${Y(p.actual)}" r="3" fill="var(--accent)"/>`).join("");
  const line = curve.map((p, i) => `${i ? "L" : "M"}${X(p.pred)},${Y(p.actual)}`).join(" ");
  return `<svg width="${S}" height="${S}" viewBox="0 0 ${S} ${S}">
    <rect x="${pad}" y="${pad}" width="${S-2*pad}" height="${S-2*pad}" fill="none" stroke="var(--border)"/>
    <line x1="${pad}" y1="${S-pad}" x2="${S-pad}" y2="${pad}" stroke="var(--muted)" stroke-dasharray="3" opacity="0.6"/>
    <path d="${line}" fill="none" stroke="var(--accent)" stroke-width="1.5" opacity="0.5"/>
    ${pts}
    <text x="${S/2-30}" y="${S-4}">predicted →</text>
    <text x="2" y="${S/2}" transform="rotate(-90 8 ${S/2})">actual →</text>
    <text x="${S-70}" y="${pad+10}">perfect = diagonal</text>
  </svg>`;
}

load().catch((e) => { $("#verdict").textContent = "Error loading findings: " + e.message; });
