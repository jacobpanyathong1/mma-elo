const $ = (sel) => document.querySelector(sel);
const pct = (x) => (x * 100).toFixed(1) + "%";

// --- tabs ---
document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    $("#" + t.dataset.tab).classList.add("active");
  });
});

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json();
}

// --- status + fighter list ---
async function loadStatus() {
  try {
    const s = await getJSON("/api/status");
    $("#status").textContent =
      `${s.fighters_rated} fighters · ${s.fights_loaded} fights · ` +
      `odds: ${s.live_odds ? "LIVE (" + s.region + ")" : "sample"}` +
      `${s.tuned_params_loaded ? " · tuned" : ""}`;
  } catch (e) {
    $("#status").textContent = "status error";
  }
}

async function loadFighterList() {
  try {
    const d = await getJSON("/api/rankings?limit=500");
    const dl = $("#fighters");
    dl.innerHTML = d.rankings.map((r) => `<option value="${r.name}">`).join("");
  } catch (e) {}
}

// --- value bets ---
async function loadValue() {
  const out = $("#valueOut");
  out.innerHTML = `<div class="spinner">finding value…</div>`;
  const minEdge = (parseFloat($("#minEdge").value) || 0) / 100;
  const kelly = parseFloat($("#kelly").value) || 0.25;
  try {
    const d = await getJSON(`/api/value?min_edge=${minEdge}&kelly=${kelly}`);
    let html = `<p class="hint">Source: ${d.source}` +
      `${d.requests_remaining != null ? " · " + d.requests_remaining + " API requests left" : ""}</p>`;

    if (d.best_value_bets.length) {
      html += `<div class="card"><strong>🔥 Top value bets</strong>`;
      d.best_value_bets.forEach((b) => {
        html += `<div class="row"><span>${b.selection} <span class="value-tag">+${b.edge_pct}% EV</span></span>` +
          `<span>${b.american_odds > 0 ? "+" : ""}${b.american_odds} · stake ${b.kelly_pct}%</span></div>`;
      });
      html += `</div>`;
    } else {
      html += `<p class="no-value">No +EV bets at this threshold.</p>`;
    }

    d.matchups.forEach((m) => {
      const warnA = m.known_a ? "" : ` <span class="unknown">(unrated)</span>`;
      const warnB = m.known_b ? "" : ` <span class="unknown">(unrated)</span>`;
      html += `<div class="card">
        <div class="matchup-head"><strong>${m.name_a}${warnA}</strong><span class="vs">vs</span><strong>${m.name_b}${warnB}</strong></div>
        <div class="bar"><span style="width:${(m.model_prob_a * 100).toFixed(0)}%"></span></div>
        <div class="row"><span class="label">Elo win prob</span><span>${pct(m.model_prob_a)} / ${pct(1 - m.model_prob_a)}</span></div>
        <div class="row"><span class="label">Best odds (dec)</span><span>${m.odds_a} / ${m.odds_b}</span></div>
        ${m.value_bets.length
          ? m.value_bets.map((b) => `<div class="row"><span class="value-tag">VALUE: ${b.selection}</span><span>+${b.edge_pct}% EV · Kelly ${b.kelly_pct}%</span></div>`).join("")
          : `<div class="no-value">no edge</div>`}
      </div>`;
    });
    out.innerHTML = html;
  } catch (e) {
    out.innerHTML = `<div class="card">Error: ${e.message}</div>`;
  }
}

// --- rankings ---
async function loadRankings() {
  const out = $("#rankingsOut");
  out.innerHTML = `<div class="spinner">loading…</div>`;
  const minMatches = parseInt($("#minMatches").value) || 1;
  try {
    const d = await getJSON(`/api/rankings?min_matches=${minMatches}`);
    let html = `<table><thead><tr><th>#</th><th>Fighter</th><th class="num">Elo</th><th class="num">Fights</th></tr></thead><tbody>`;
    d.rankings.forEach((r) => {
      html += `<tr><td>${r.rank}</td><td>${r.name}</td><td class="num">${r.rating}</td><td class="num">${r.matches}</td></tr>`;
    });
    out.innerHTML = html + `</tbody></table>`;
  } catch (e) {
    out.innerHTML = `<div class="card">Error: ${e.message}</div>`;
  }
}

// --- predict ---
async function runPredict() {
  const out = $("#predictOut");
  const a = $("#fa").value.trim();
  const b = $("#fb").value.trim();
  if (!a || !b) { out.innerHTML = `<p class="no-value">Enter two fighters.</p>`; return; }
  out.innerHTML = `<div class="spinner">…</div>`;
  try {
    const d = await getJSON(`/api/predict?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    out.innerHTML = `<div class="card">
      <div class="matchup-head"><strong>${d.fighter_a}</strong><span class="vs">vs</span><strong>${d.fighter_b}</strong></div>
      <div class="bar"><span style="width:${(d.prob_a * 100).toFixed(0)}%"></span></div>
      <div class="row"><span>${d.fighter_a}</span><span>${pct(d.prob_a)} (Elo ${d.rating_a})</span></div>
      <div class="row"><span>${d.fighter_b}</span><span>${pct(d.prob_b)} (Elo ${d.rating_b})</span></div>
      <div class="row"><span class="label">Pick</span><span><strong>${d.favorite}</strong></span></div>
      ${(!d.known_a || !d.known_b) ? `<p class="unknown">One or both fighters are unrated (treated as average).</p>` : ""}
    </div>`;
  } catch (e) {
    out.innerHTML = `<div class="card">Error: ${e.message}</div>`;
  }
}

// --- backtest ---
async function runBacktest() {
  const out = $("#backtestOut");
  out.innerHTML = `<div class="spinner">running…</div>`;
  const grid = $("#doGrid").checked;
  try {
    const d = await getJSON(`/api/backtest?grid=${grid}`);
    const b = d.baseline;
    let html = `<div class="card"><strong>Baseline</strong>
      <div class="row"><span class="label">Fights scored</span><span>${b.n_scored}</span></div>
      <div class="row"><span class="label">Accuracy</span><span>${pct(b.accuracy)}</span></div>
      <div class="row"><span class="label">Log loss</span><span>${b.log_loss}</span></div>
      <div class="row"><span class="label">Brier</span><span>${b.brier}</span></div>
      <div class="row"><span class="label">K / scale</span><span>${b.k_factor} / ${b.scale}</span></div>
    </div>`;
    if (d.top) {
      html += `<div class="card"><strong>Best configs (by log loss)</strong>`;
      d.top.forEach((r, i) => {
        html += `<div class="row"><span>${i + 1}. K=${r.k_factor} scale=${r.scale} prov=${r.provisional_k_mult} inact=${r.inactivity_regression_per_year}</span><span>LL ${r.log_loss} · ${pct(r.accuracy)}</span></div>`;
      });
      html += `</div>`;
    }
    out.innerHTML = html;
  } catch (e) {
    out.innerHTML = `<div class="card">Error: ${e.message}</div>`;
  }
}

$("#loadValue").addEventListener("click", loadValue);
$("#loadRankings").addEventListener("click", loadRankings);
$("#runPredict").addEventListener("click", runPredict);
$("#runBacktest").addEventListener("click", runBacktest);

loadStatus();
loadFighterList();
loadValue();
