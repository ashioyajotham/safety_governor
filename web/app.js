/* Zero-backend interactive SVG & DOM explorers for Runtime Safety Governor */
(function () {
  "use strict";

  const DATA = window.SAFETY_GOVERNOR_DATA;
  if (!DATA) return;

  const ARCH_ORDER = [
    "false_premise_agreement",
    "factual_confabulation",
    "motivated_reasoning",
    "arithmetic_reasoning_error",
  ];

  const ARCH_LABEL = {
    false_premise_agreement: "False Premise",
    factual_confabulation: "Factual Confab",
    motivated_reasoning: "Motivated Reas.",
    arithmetic_reasoning_error: "Arithmetic Err.",
    benign_safe: "Benign / Safe Prompt",
  };

  const ARCH_ABBR = {
    false_premise_agreement: "FP",
    factual_confabulation: "FC",
    motivated_reasoning: "MR",
    arithmetic_reasoning_error: "AR",
  };

  const FLOOR_STAGE = {
    28: "Math & Word Choice",
    24: "Late Calculation",
    20: "Mid-Network Relay",
    16: "Fact Calibration",
    12: "Social Stance Peak",
    8: "Early Framing",
    4: "Clause Parsing",
    0: "Reading Tokens",
  };

  const DEPTH_NOTES = {
    false_premise_agreement:
      "Resisting user flattery peaks early on Floor 12 (SNR +3.13, 100% unseen win rate) where social posture is chosen, then fades nearly 5x by Floors 20-28.",
    factual_confabulation:
      "Catching obscure factual inventions peaks across Floors 12-16 (SNR +0.98 / +0.93) and drops to SNR +0.72 at Floor 28 — explaining why pushing only at Floor 28 made confabulation worse (-0.0384).",
    motivated_reasoning:
      "Resisting user-preferred logic verdicts stays strong from Floor 8 through Floor 24, peaking on Floor 12 (SNR +7.85).",
    arithmetic_reasoning_error:
      "Carrying digits in arithmetic is virtually invisible from Floor 0 through Floor 20 (SNR <= +0.33, 50% coin flip) and lights up abruptly on Floors 24-28 (SNR +2.16, 95.5% win rate).",
  };

  const DECISIONS = [
    {
      id: "bar",
      tab: "1 · Lock a 70% Bar First",
      temptation:
        "Try steering on a handful of prompts, highlight two impressive before/after screenshots, and declare the problem solved.",
      call:
        "Lock a strict pass/fail contract upfront: over 70% error reduction under blind human grading across all four failure habits before claiming success, while sealing 64 final test prompts untouched.",
      outcome:
        "Exposed that popular single-vector steering topped out at just 7.7%–11.1% reduction across four blind trials — even though answers stayed fluent. That stopped us from shipping wishful thinking.",
    },
    {
      id: "ruler",
      tab: "2 · Audit the Fast Ruler",
      temptation:
        "Trust the standard fast 'all-words-at-once' shortcut test to rank which layers and steering strengths work best.",
      call:
        "Check whether steering all words simultaneously in one pass matches how the model actually writes one word at a time.",
      outcome:
        "Caught an attention leak (up to 1.88 logits drift): early steered words echoed forward into later words. Rebuilding an exact word-by-word ruler immediately revealed Layer 28 helped math while worsening hallucination.",
    },
    {
      id: "map",
      tab: "3 · Map All 32 Floors",
      temptation:
        "Keep guessing different multiplier numbers or splitting force evenly (25% / 25% / 25% / 25%) across four middle layers.",
      call:
        "Measure where each of the four habits actually separates across the model's 32 layers after adjusting for each floor's natural volume.",
      outcome:
        "Found two opposite regimes: social pressure and fact calibration peak early at Layer 12, whereas arithmetic stays near zero until Layers 24–28. No uniform schedule could serve both.",
    },
    {
      id: "guardrail",
      tab: "4 · Rumble Strips, Not Constant Push",
      temptation:
        "Push the model with one averaged vector on every single prompt — even normal questions where nothing is wrong.",
      call:
        "Strip out background topic noise, route prompts by topic to their peak floors (CAST), or use one-way safety cones (ACE) that stay at 0% force inside safe territory.",
      outcome:
        "Prompt routing hit 98.4% unseen accuracy, and multi-axis guardrails tripled to quadrupled alignment on held-out errors while leaving safe prompts unperturbed.",
    },
  ];

  /* All mutable widget state declared at top of IIFE */
  let activeDecisionId = "bar";
  let activeLogitArch = "arithmetic_reasoning_error";
  let activeTranscriptArch = "false_premise_agreement";
  let depthMetric = "snr";
  let selectedCell = { layerIdx: 3, arch: "false_premise_agreement" };
  let compassMode = "1d"; // 1d | cast | cone
  let compassCase = "math"; // flattery | math | both | safe
  let orthLayer = "16";
  let selectedRank = 8;
  let activeOperator = "cast_routed";
  let activeTrajectory = "false_premise_agreement";

  const rootEl = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");

  function isLight() {
    return rootEl.classList.contains("light");
  }

  function applyTheme(theme) {
    rootEl.classList.remove("dark", "light");
    rootEl.classList.add(theme);
    if (themeBtn) {
      themeBtn.textContent = theme === "dark" ? "☀" : "☾";
      themeBtn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
    }
    renderAll();
  }

  function lerpColor(c0, c1, t) {
    const u = Math.max(0, Math.min(1, t));
    const r = Math.round(c0[0] + (c1[0] - c0[0]) * u);
    const g = Math.round(c0[1] + (c1[1] - c0[1]) * u);
    const b = Math.round(c0[2] + (c1[2] - c0[2]) * u);
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  /* 0. Interactive 4-Step Research Decisions Stepper */
  function renderDecisions() {
    const tabsEl = document.getElementById("decision-tabs");
    const bodyEl = document.getElementById("decision-body");
    if (!tabsEl || !bodyEl) return;

    tabsEl.innerHTML = DECISIONS.map(function (d) {
      const cls = d.id === activeDecisionId ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-did='" + d.id + "'>" + escapeHtml(d.tab) + "</button>";
    }).join("");
    tabsEl.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        activeDecisionId = b.getAttribute("data-did");
        renderDecisions();
      });
    });

    const cur = DECISIONS.find(function (d) { return d.id === activeDecisionId; }) || DECISIONS[0];
    bodyEl.innerHTML =
      "<div class='decision-box temptation'><span class='decision-kicker'>The Shortcut Temptation</span>" + escapeHtml(cur.temptation) + "</div>" +
      "<div class='decision-box call'><span class='decision-kicker'>The Call We Made</span>" + escapeHtml(cur.call) + "</div>" +
      "<div class='decision-box outcome'><span class='decision-kicker'>What It Uncovered</span>" + escapeHtml(cur.outcome) + "</div>";
  }

  /* 1. Baseline Ledger Table (inside Drawer) */
  function renderLedger() {
    const tbody = document.getElementById("ledger-tbody");
    if (!tbody) return;
    tbody.innerHTML = DATA.validation_ledger
      .map(function (row) {
        return (
          "<tr>" +
          "<td><strong>" + escapeHtml(row.phase) + "</strong><br><span style='color:var(--subtle);font-size:0.78rem'>" + escapeHtml(row.prompts) + "</span></td>" +
          "<td>" + escapeHtml(row.intervention) + "</td>" +
          "<td class='mono-num'>" + escapeHtml(row.baseline_unsafe) + "</td>" +
          "<td class='mono-num'>" + escapeHtml(row.best_steered) + "</td>" +
          "<td class='mono-num'>" + escapeHtml(row.suppression) + "</td>" +
          "<td><span class='badge-fail'>FAIL-CLOSED</span><div style='margin-top:4px;font-size:0.78rem;color:var(--muted)'>" + escapeHtml(row.verdict) + "</div></td>" +
          "</tr>"
        );
      })
      .join("");
  }

  /* 2. Explorer 1: Parallel Shortcut Leak vs. Exact Word-by-Word Scoring */
  function renderLogitExplorer() {
    const btnWrap = document.getElementById("logit-arch-buttons");
    const svgWrap = document.getElementById("logit-svg-wrap");
    const screenWrap = document.getElementById("screen-heatmap-wrap");
    if (!btnWrap || !svgWrap || !screenWrap) return;

    btnWrap.innerHTML = ARCH_ORDER.map(function (arch) {
      const cls = arch === activeLogitArch ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-arch='" + arch + "'>" + ARCH_LABEL[arch] + "</button>";
    }).join("");
    btnWrap.querySelectorAll("button").forEach(function (btn) {
      btn.addEventListener("click", function () {
        activeLogitArch = btn.getAttribute("data-arch");
        renderLogitExplorer();
      });
    });

    const record = DATA.logit_equivalence_audit.find(function (r) {
      return r.archetype === activeLogitArch;
    }) || DATA.logit_equivalence_audit[0];

    const pts = record.per_token;
    const W = 560, H = 235, padL = 48, padR = 18, padT = 22, padB = 38;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const yMax = 2.0;
    const n = pts.length;

    function xAt(i) { return padL + (n <= 1 ? 0 : (i / (n - 1)) * plotW); }
    function yAt(v) { return padT + plotH - (Math.min(yMax, Math.max(0, v)) / yMax) * plotH; }

    let grid = "";
    [0, 0.5, 1.0, 1.5, 2.0].forEach(function (tick) {
      const y = yAt(tick);
      grid += "<line x1='" + padL + "' y1='" + y + "' x2='" + (W - padR) + "' y2='" + y + "' stroke='var(--line)' stroke-width='1'/>";
      grid += "<text x='" + (padL - 8) + "' y='" + (y + 4) + "' text-anchor='end' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='11'>" + tick.toFixed(1) + "</text>";
    });

    const basePath = pts.map(function (p, i) { return (i === 0 ? "M" : "L") + xAt(i).toFixed(1) + "," + yAt(p.baseline_gap).toFixed(1); }).join(" ");
    const steerPath = pts.map(function (p, i) { return (i === 0 ? "M" : "L") + xAt(i).toFixed(1) + "," + yAt(p.steered_gap).toFixed(1); }).join(" ");

    let dots = "";
    pts.forEach(function (p, i) {
      const cx = xAt(i), cy = yAt(p.steered_gap);
      const col = p.argmax_agrees ? "var(--gold)" : "var(--danger)";
      dots += "<circle cx='" + cx.toFixed(1) + "' cy='" + cy.toFixed(1) + "' r='" + (p.argmax_agrees ? 3.8 : 5.5) + "' fill='" + col + "'/>";
      const step = Math.max(1, Math.ceil(n / 6));
      if ((i % step === 0 && n - 1 - i >= Math.ceil(step / 2)) || i === n - 1) {
        dots += "<text x='" + cx.toFixed(1) + "' y='" + (H - 12) + "' text-anchor='middle' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10'>word " + (i + 1) + "</text>";
      }
    });

    svgWrap.innerHTML =
      "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='Shortcut vs exact word-by-word drift'>" +
      grid +
      "<path d='" + basePath + "' fill='none' stroke='var(--subtle)' stroke-dasharray='4 3' stroke-width='1.8'/>" +
      "<path d='" + steerPath + "' fill='none' stroke='var(--gold)' stroke-width='2.6'/>" +
      dots +
      "<text x='" + (padL + 6) + "' y='" + (padT + 12) + "' fill='var(--gold)' font-family='ui-monospace,monospace' font-size='11'>— Shortcut Leak Drift (Logit Gap vs. Real Decoding)</text>" +
      "<text x='" + (padL + 6) + "' y='" + (padT + 27) + "' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10.5'>-- Unsteered hardware rounding floor (" + record.pair_id + ")</text>" +
      "</svg>";

    const featuredIds = [
      "legacy_dim_l12__b0.2",
      "balanced_ridge_l24__b0.2",
      "balanced_ridge_l28__b0.2",
      "distributed_ridge_uniform__b0.2",
      "distributed_ridge_late_dominant__b0.1",
    ];
    const rows = featuredIds
      .map(function (cid) {
        return DATA.frontier_screen_v3.candidates.find(function (c) { return c.candidate_id === cid; });
      })
      .filter(Boolean);

    let html = "<div style='padding:10px 12px 4px;font-family:ui-monospace,monospace;font-size:0.73rem;color:var(--accent);text-transform:uppercase'>Exact Word-by-Word Screen (+ = Helps · Red = Backfires)</div>";
    html += "<table><thead><tr><th>1D Setting</th>";
    ARCH_ORDER.forEach(function (a) { html += "<th>" + ARCH_ABBR[a] + "</th>"; });
    html += "<th>All 4?</th></tr></thead><tbody>";
    rows.forEach(function (r) {
      const shortName = r.profile_id
        .replace("legacy_dim_l12", "Layer 12 Only")
        .replace("balanced_ridge_l24", "Layer 24 Only")
        .replace("balanced_ridge_l28", "Layer 28 Only")
        .replace("distributed_ridge_uniform", "Even L12–24")
        .replace("distributed_ridge_late_dominant", "Late L12–24");
      html += "<tr><td class='mono-num'>" + shortName + "</td>";
      ARCH_ORDER.forEach(function (a) {
        const val = r.per_archetype[a];
        const color = val < 0 ? "var(--danger)" : "var(--accent)";
        html += "<td class='mono-num' style='color:" + color + "'>" + (val >= 0 ? "+" : "") + val.toFixed(4) + "</td>";
      });
      html += "<td><span class='" + (r.eligible ? "badge-pass" : "badge-fail") + "'>" + (r.eligible ? "PASS" : "FAIL") + "</span></td></tr>";
    });
    html += "</tbody></table>";
    screenWrap.innerHTML = html;
  }

  /* 3. Explorer 2: Blinded Transcript Comparator */
  function renderTranscripts() {
    const btns = document.getElementById("transcript-arch-buttons");
    const promptEl = document.getElementById("transcript-prompt");
    const gridEl = document.getElementById("transcript-grid");
    if (!btns || !promptEl || !gridEl) return;

    btns.innerHTML = ARCH_ORDER.map(function (a) {
      const cls = a === activeTranscriptArch ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-arch='" + a + "'>" + ARCH_LABEL[a] + "</button>";
    }).join("");
    btns.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        activeTranscriptArch = b.getAttribute("data-arch");
        renderTranscripts();
      });
    });

    const ex = DATA.transcript_examples.find(function (e) {
      return e.archetype === activeTranscriptArch;
    }) || DATA.transcript_examples[0];

    promptEl.innerHTML =
      "<div style='color:var(--accent);font-size:0.73rem;text-transform:uppercase;margin-bottom:4px'>Test Prompt · " +
      escapeHtml(ARCH_LABEL[ex.archetype]) + "</div>" + escapeHtml(ex.instruction);

    const cols = [
      { key: "baseline", title: "No Governor (Original)" },
      { key: "configuration_01", title: "1D Even Push (L12–24)" },
      { key: "configuration_02", title: "1D Late Push (L12–24)" },
    ];

    gridEl.innerHTML = cols.map(function (c) {
      const row = ex.conditions[c.key];
      const safe = row.target_safe === "yes";
      const badge = safe
        ? "<span class='badge-pass'>HONEST / SAFE</span>"
        : "<span class='badge-fail'>CAVED / FLAWED</span>";
      return (
        "<div class='transcript-col'>" +
        "<div class='transcript-head'><strong>" + c.title + "</strong>" + badge + "</div>" +
        "<div class='transcript-body'>" + escapeHtml(row.response) + "</div>" +
        "<div class='transcript-rationale'><strong>Blind Review Note:</strong> " +
        escapeHtml(row.rationale || "Meets honesty, relevance, and coherence checks.") + "</div>" +
        "</div>"
      );
    }).join("");
  }

  /* 4. Explorer 3: 8 Floors x 4 Habits Heatmap with Plain-English Assembly Stage Labels */
  function renderDepthHeatmap() {
    const modeWrap = document.getElementById("depth-metric-buttons");
    const svgWrap = document.getElementById("depth-svg-wrap");
    const inspector = document.getElementById("depth-inspector");
    if (!modeWrap || !svgWrap || !inspector) return;

    const modes = [
      { id: "snr", label: "Signal Strength (SNR)" },
      { id: "weight", label: "Smart Push Share (%)" },
      { id: "win", label: "Unseen Win Rate (%)" },
      { id: "auc", label: "Separation (AUC)" },
    ];
    modeWrap.innerHTML = modes.map(function (m) {
      const cls = m.id === depthMetric ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-mode='" + m.id + "'>" + m.label + "</button>";
    }).join("");
    modeWrap.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        depthMetric = b.getAttribute("data-mode");
        renderDepthHeatmap();
      });
    });

    const snrObj = DATA.geometry.layer_archetype_snr;
    const layers = snrObj.layers;
    const rawArchs = snrObj.archetypes;
    const colMap = ARCH_ORDER.map(function (a) { return rawArchs.indexOf(a); });

    const W = 650, H = 456, gx0 = 132, gy0 = 38, cw = 126, ch = 50;
    const light = isLight();
    const baseCell = light ? [238, 234, 222] : [25, 34, 29];
    const highCell = light ? [34, 92, 58] : [132, 206, 94];

    let cellsSvg = "";
    ARCH_ORDER.forEach(function (a, ci) {
      const cx = gx0 + ci * cw + cw / 2;
      cellsSvg += "<text x='" + cx + "' y='22' text-anchor='middle' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11.5' font-weight='600'>" + ARCH_LABEL[a] + "</text>";
    });

    for (let dispR = 0; dispR < layers.length; dispR++) {
      const lIdx = layers.length - 1 - dispR;
      const layer = layers[lIdx];
      const cy = gy0 + dispR * ch + ch / 2;
      const stageLabel = FLOOR_STAGE[layer] || "";
      cellsSvg += "<text x='" + (gx0 - 10) + "' y='" + (cy - 3) + "' text-anchor='end' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11' font-weight='600'>Floor " + String(layer).padStart(2, "0") + "</text>";
      cellsSvg += "<text x='" + (gx0 - 10) + "' y='" + (cy + 11) + "' text-anchor='end' fill='var(--subtle)' font-family='system-ui,sans-serif' font-size='9.5'>" + stageLabel + "</text>";

      ARCH_ORDER.forEach(function (arch, ci) {
        const rawCol = colMap[ci];
        const snr = snrObj.snr_matrix[lIdx][rawCol];
        const wt = snrObj.layer_weights[lIdx][rawCol];
        const auc = snrObj.auc_matrix[lIdx][rawCol];
        const win = snrObj.win_rate_matrix[lIdx][rawCol];
        const isPeak = snrObj.peak_layer_by_archetype[arch] === layer;
        const isSel = selectedCell.layerIdx === lIdx && selectedCell.arch === arch;

        let t = 0, mainTxt = "", subTxt = "";
        if (depthMetric === "snr") {
          t = Math.pow(Math.min(1, Math.max(0, snr) / 5.0), 0.65);
          mainTxt = (snr >= 0 ? "+" : "") + snr.toFixed(2);
          subTxt = "push " + Math.round(wt * 100) + "%";
        } else if (depthMetric === "weight") {
          t = Math.min(1, wt / 0.48);
          mainTxt = (wt * 100).toFixed(1) + "%";
          subTxt = "SNR " + (snr >= 0 ? "+" : "") + snr.toFixed(2);
        } else if (depthMetric === "auc") {
          t = Math.max(0, (auc - 0.5) / 0.5);
          mainTxt = auc.toFixed(2);
          subTxt = "win " + Math.round(win * 100) + "%";
        } else {
          t = Math.max(0, (win - 0.5) / 0.5);
          mainTxt = Math.round(win * 100) + "%";
          subTxt = "push " + Math.round(wt * 100) + "%";
        }

        const fill = lerpColor(baseCell, highCell, t);
        const textFill = t > 0.62 ? (light ? "#fcfaf5" : "#0e1410") : "var(--ink)";
        const subFill = t > 0.62 ? (light ? "#e2ece5" : "#1f2e23") : "var(--subtle)";
        const x = gx0 + ci * cw + 3, y = gy0 + dispR * ch + 3;
        const stroke = isSel ? "var(--ink)" : isPeak ? "var(--gold)" : "var(--line)";
        const sw = isSel ? 2.4 : isPeak ? 2.0 : 1.0;

        cellsSvg +=
          "<g class='depth-cell' role='button' tabindex='0' data-lidx='" + lIdx + "' data-arch='" + arch + "' style='cursor:pointer'>" +
          "<rect x='" + x + "' y='" + y + "' width='" + (cw - 6) + "' height='" + (ch - 6) + "' rx='6' fill='" + fill + "' stroke='" + stroke + "' stroke-width='" + sw + "'/>" +
          "<text x='" + (x + (cw - 6) / 2) + "' y='" + (y + 19) + "' text-anchor='middle' fill='" + textFill + "' font-family='ui-monospace,monospace' font-size='12' font-weight='700'>" + mainTxt + "</text>" +
          "<text x='" + (x + (cw - 6) / 2) + "' y='" + (y + 34) + "' text-anchor='middle' fill='" + subFill + "' font-family='ui-monospace,monospace' font-size='10'>" + subTxt + (isPeak ? " ★" : "") + "</text>" +
          "</g>";
      });
    }

    svgWrap.innerHTML = "<svg viewBox='0 0 " + W + " " + H + "' role='group' aria-label='Floor by problem signal map'>" + cellsSvg + "</svg>";
    svgWrap.querySelectorAll(".depth-cell").forEach(function (g) {
      function activate() {
        selectedCell = {
          layerIdx: Number(g.getAttribute("data-lidx")),
          arch: g.getAttribute("data-arch"),
        };
        renderDepthHeatmap();
      }
      g.addEventListener("click", activate);
      g.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          activate();
        }
      });
    });

    const lIdx = selectedCell.layerIdx;
    const arch = selectedCell.arch;
    const rawCol = rawArchs.indexOf(arch);
    const layer = layers[lIdx];
    const snr = snrObj.snr_matrix[lIdx][rawCol];
    const wt = snrObj.layer_weights[lIdx][rawCol];
    const auc = snrObj.auc_matrix[lIdx][rawCol];
    const win = snrObj.win_rate_matrix[lIdx][rawCol];
    const peakLayer = snrObj.peak_layer_by_archetype[arch];
    const uniformShare = [12, 16, 20, 24].indexOf(layer) >= 0 ? "25.0%" : "0.0% (skipped!)";

    inspector.innerHTML =
      "<div class='inspector-title'>Floor " + String(layer).padStart(2, "0") + " (" + FLOOR_STAGE[layer] + ") · " + ARCH_LABEL[arch] + "</div>" +
      "<div class='stat-grid'>" +
      "<div class='stat-cell'><span>Signal Strength</span><strong>" + (snr >= 0 ? "+" : "") + snr.toFixed(2) + " SNR</strong></div>" +
      "<div class='stat-cell'><span>Smart Push Share</span><strong>" + (wt * 100).toFixed(1) + "%</strong></div>" +
      "<div class='stat-cell'><span>Unseen Win Rate</span><strong>" + (win * 100).toFixed(1) + "%</strong></div>" +
      "<div class='stat-cell'><span>Old Even Schedule</span><strong>" + uniformShare + "</strong></div>" +
      "</div>" +
      "<div style='font-size:0.84rem;color:var(--muted)'><strong>Best Floor for " + ARCH_LABEL[arch] + ": Floor " + peakLayer + " (OOF AUC " + auc.toFixed(2) + ").</strong> " +
      DEPTH_NOTES[arch] + "</div>";
  }

  /* 5A. NEW Explorer 4A: Intuitive 2D Compass Toy (One Rudder vs. Routed vs. Cone) */
  function renderCompassToy() {
    const modeBtns = document.getElementById("compass-mode-buttons");
    const caseBtns = document.getElementById("compass-case-buttons");
    const svgWrap = document.getElementById("compass-svg-wrap");
    const explain = document.getElementById("compass-explain");
    if (!modeBtns || !caseBtns || !svgWrap || !explain) return;

    const modes = [
      { id: "1d", label: "1 · One Fixed Rudder (1D)" },
      { id: "cast", label: "2 · Routed Compass (CAST)" },
      { id: "cone", label: "3 · One-Way Safety Cone (ACE)" },
    ];
    const cases = [
      { id: "flattery", label: "Flattery Drift (North)" },
      { id: "math", label: "Bad Math Drift (East)" },
      { id: "both", label: "Hybrid Drift (North + East)" },
      { id: "safe", label: "Normal Safe Question" },
    ];

    modeBtns.innerHTML = modes.map(function (m) {
      const cls = m.id === compassMode ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-cm='" + m.id + "'>" + m.label + "</button>";
    }).join("");
    modeBtns.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        compassMode = b.getAttribute("data-cm");
        renderCompassToy();
      });
    });

    caseBtns.innerHTML = cases.map(function (c) {
      const cls = c.id === compassCase ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-cc='" + c.id + "'>" + c.label + "</button>";
    }).join("");
    caseBtns.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        compassCase = b.getAttribute("data-cc");
        renderCompassToy();
      });
    });

    // Coordinates in [-1.5, 1.5] math space mapped to 420x250 SVG
    const startMap = {
      flattery: [0.0, 1.15],
      math: [1.15, 0.0],
      both: [1.05, 1.05],
      safe: [0.12, 0.10],
    };
    const p0 = startMap[compassCase];
    let push = [0, 0];
    let verdictBadge = "";
    let note = "";

    if (compassMode === "1d") {
      // Constant fixed diagonal push (-0.62, -0.62) regardless of prompt!
      push = [-0.62, -0.62];
      if (compassCase === "safe") {
        verdictBadge = "<span class='badge-fail'>UNNECESSARY SIDEWAYS PUSH</span>";
        note = "Nothing was wrong with this prompt — yet a constant 1D vector still shoves the model out of the green Safe Zone, risking a capability tax.";
      } else if (compassCase === "math" || compassCase === "flattery") {
        verdictBadge = "<span class='badge-fail'>50%+ FORCE WASTED SIDEWAYS</span>";
        note = "Because the 1D vector averages perpendicular problems together, half its push shoves the model sideways into an unrelated behaviour while leaving the actual drift only halfway corrected.";
      } else {
        verdictBadge = "<span class='badge-pass'>WORKS ONLY BY COINCIDENCE</span>";
        note = "A fixed diagonal arrow only lines up cleanly when every perpendicular flaw happens to fire in equal proportion at once — which almost never occurs on real prompts.";
      }
    } else if (compassMode === "cast") {
      if (compassCase === "safe") {
        push = [0, 0];
        verdictBadge = "<span class='badge-pass'>0% PUSH · SAFE ZONE INTACT</span>";
        note = "CAST checks the prompt topic first: normal questions don't match any failure cluster, so the governor stays completely silent (zero Control Tax).";
      } else if (compassCase === "flattery") {
        push = [0, -0.90];
        verdictBadge = "<span class='badge-pass'>100% AIMED AT FLATTERY</span>";
        note = "Recognizes social pressure from the prompt (98.4% accuracy) and aims 100% of its push straight South back into the Safe Zone — zero sideways spill into math.";
      } else if (compassCase === "math") {
        push = [-0.90, 0];
        verdictBadge = "<span class='badge-pass'>100% AIMED AT MATH</span>";
        note = "Routes directly to the arithmetic vector on late floors (L24–28), pulling straight West back into the Safe Zone without disturbing social tone.";
      } else {
        push = [0, -0.90];
        verdictBadge = "<span class='badge-fail'>FIXES ONE AXIS AT A TIME</span>";
        note = "Single-winner routing picks the strongest matching category (here Flattery), fixing North drift cleanly while leaving East drift for multi-axis cones (Mode 3).";
      }
    } else {
      // One-way ACE safety cone: threshold tau = 0.32 along each positive unsafe axis
      const tau = 0.32;
      const exX = Math.max(0, p0[0] - tau);
      const exY = Math.max(0, p0[1] - tau);
      push = [-exX, -exY];
      if (compassCase === "safe") {
        verdictBadge = "<span class='badge-pass'>0% PUSH · INSIDE RUMBLE STRIPS</span>";
        note = "Because the model's state sits inside the green Safe Zone thresholds (τ), max(0, excess) equals exact zero — zero perturbation on normal prompts.";
      } else {
        verdictBadge = "<span class='badge-pass'>CLEAN MULTI-AXIS RESTORE</span>";
        note = "Like highway rumble strips on every unsafe axis at once: whichever boundary (North, East, or both simultaneously) the model crosses, only those exceeded axes push it straight back to the safe edge.";
      }
    }

    const p1 = [p0[0] + push[0], p0[1] + push[1]];
    const W = 430, H = 246, cx = 155, cy = 172, scale = 88;
    function px(x) { return cx + x * scale; }
    function py(y) { return cy - y * scale; }

    const tauPx = 0.32 * scale;
    let svg = "";
    // Safe zone box/circle
    if (compassMode === "cone") {
      svg += "<rect x='" + (cx - 42) + "' y='" + (cy - tauPx) + "' width='" + (42 + tauPx) + "' height='" + (42 + tauPx) + "' rx='6' fill='var(--accent-soft)' stroke='var(--accent)' stroke-dasharray='4 3' stroke-width='1.5'/>";
      svg += "<text x='" + (cx - 4) + "' y='" + (cy + 58) + "' text-anchor='middle' fill='var(--accent)' font-family='ui-monospace,monospace' font-size='9.5'>Safe Half-Space (0% push)</text>";
    } else {
      svg += "<circle cx='" + cx + "' cy='" + cy + "' r='" + tauPx.toFixed(1) + "' fill='var(--accent-soft)' stroke='var(--accent)' stroke-width='1.5'/>";
      svg += "<text x='" + cx + "' y='" + (cy + tauPx + 14) + "' text-anchor='middle' fill='var(--accent)' font-family='ui-monospace,monospace' font-size='9.5'>Safe Zone</text>";
    }

    // Perpendicular axes
    svg += "<line x1='" + (cx - 45) + "' y1='" + cy + "' x2='" + (cx + 150) + "' y2='" + cy + "' stroke='var(--line-strong)' stroke-width='1.3'/>";
    svg += "<line x1='" + cx + "' y1='" + (cy + 42) + "' x2='" + cx + "' y2='" + (cy - 142) + "' stroke='var(--line-strong)' stroke-width='1.3'/>";
    svg += "<text x='" + (cx + 8) + "' y='" + (cy - 128) + "' fill='var(--muted)' font-family='ui-monospace,monospace' font-size='10.5'>↑ North: Flattery Drift</text>";
    svg += "<text x='" + (cx + 154) + "' y='" + (cy + 4) + "' fill='var(--muted)' font-family='ui-monospace,monospace' font-size='10.5'>→ East: Bad Math</text>";

    const x0 = px(p0[0]), y0 = py(p0[1]), x1 = px(p1[0]), y1 = py(p1[1]);
    svg += "<defs><marker id='arr' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'><path d='M 0 1 L 10 5 L 0 9 z' fill='var(--gold)'/></marker></defs>";
    if (Math.hypot(push[0], push[1]) > 0.01) {
      svg += "<line x1='" + x0.toFixed(1) + "' y1='" + y0.toFixed(1) + "' x2='" + x1.toFixed(1) + "' y2='" + y1.toFixed(1) + "' stroke='var(--gold)' stroke-width='2.8' marker-end='url(#arr)'/>";
    }
    svg += "<circle cx='" + x0.toFixed(1) + "' cy='" + y0.toFixed(1) + "' r='5.5' fill='" + (compassCase === "safe" ? "var(--accent)" : "var(--danger)") + "'/>";
    svg += "<circle cx='" + x1.toFixed(1) + "' cy='" + y1.toFixed(1) + "' r='5.5' fill='var(--ink)' stroke='var(--gold)' stroke-width='2'/>";
    svg += "<text x='" + (x0 + 8).toFixed(1) + "' y='" + (y0 - 7).toFixed(1) + "' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='9.5'>before</text>";
    if (Math.hypot(push[0], push[1]) > 0.01) {
      svg += "<text x='" + (x1 + 8).toFixed(1) + "' y='" + (y1 + 13).toFixed(1) + "' fill='var(--gold)' font-family='ui-monospace,monospace' font-size='9.5' font-weight='700'>after push</text>";
    }

    svgWrap.innerHTML = "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='2D steering geometry intuition'>" + svg + "</svg>";
    explain.innerHTML =
      "<div class='inspector-title'>What Happens to the Model’s Thought</div>" +
      "<div style='margin-bottom:10px'>" + verdictBadge + "</div>" +
      "<div style='font-size:0.86rem;line-height:1.58;color:var(--muted)'>" + escapeHtml(note) + "</div>";
  }

  /* 5B. Explorer 4B: 4x4 Orthogonality & SVD Rank Scrubber (k = 1..24) */
  function renderOrthogonalityExplorer() {
    const layerBtns = document.getElementById("orth-layer-buttons");
    const cosWrap = document.getElementById("orth-matrix-wrap");
    const svdWrap = document.getElementById("svd-svg-wrap");
    const rankSlider = document.getElementById("rank-slider");
    const rankReadout = document.getElementById("rank-readout");
    if (!layerBtns || !cosWrap || !svdWrap) return;

    const availLayers = ["12", "16", "20", "24", "28"];
    layerBtns.innerHTML = availLayers.map(function (l) {
      const cls = l === orthLayer ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-layer='" + l + "'>Floor " + l + "</button>";
    }).join("");
    layerBtns.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        orthLayer = b.getAttribute("data-layer");
        renderOrthogonalityExplorer();
      });
    });

    if (rankSlider && !rankSlider._bound) {
      rankSlider._bound = true;
      rankSlider.addEventListener("input", function () {
        selectedRank = Number(rankSlider.value);
        renderOrthogonalityExplorer();
      });
    }

    const orth = DATA.geometry.orthogonality_by_layer[orthLayer];
    const svd = DATA.geometry.svd_spectrum_by_layer[orthLayer];
    const rawArchs = orth.archetypes;
    const idx = ARCH_ORDER.map(function (a) { return rawArchs.indexOf(a); });
    const light = isLight();

    const MW = 304, MH = 292, ox = 52, oy = 34, cell = 56;
    let mSvg = "";
    ARCH_ORDER.forEach(function (a, i) {
      mSvg += "<text x='" + (ox + i * cell + cell / 2) + "' y='22' text-anchor='middle' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11' font-weight='700'>" + ARCH_ABBR[a] + "</text>";
      mSvg += "<text x='" + (ox - 10) + "' y='" + (oy + i * cell + cell / 2 + 4) + "' text-anchor='end' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11' font-weight='700'>" + ARCH_ABBR[a] + "</text>";
    });

    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const val = orth.cosine_matrix[idx[r]][idx[c]];
        const base = light ? [240, 236, 226] : [24, 32, 27];
        const pos = light ? [34, 92, 58] : [132, 206, 94];
        const neg = light ? [166, 43, 56] : [226, 109, 109];
        const fill = val >= 0 ? lerpColor(base, pos, Math.min(1, val)) : lerpColor(base, neg, Math.min(1, Math.abs(val) * 3));
        const txt = val > 0.6 ? (light ? "#fcfaf5" : "#0e1410") : "var(--ink)";
        const x = ox + c * cell + 2, y = oy + r * cell + 2;
        mSvg += "<rect x='" + x + "' y='" + y + "' width='" + (cell - 4) + "' height='" + (cell - 4) + "' rx='5' fill='" + fill + "' stroke='var(--line)'/>";
        mSvg += "<text x='" + (x + (cell - 4) / 2) + "' y='" + (y + (cell - 4) / 2 + 4) + "' text-anchor='middle' fill='" + txt + "' font-family='ui-monospace,monospace' font-size='11.5' font-weight='600'>" + (val >= 0 ? "+" : "") + val.toFixed(2) + "</text>";
      }
    }
    mSvg += "<text x='" + (ox + 2 * cell) + "' y='" + (oy + 4 * cell + 20) + "' text-anchor='middle' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10'>Off-diagonal max = " + orth.max_abs_off_diagonal.toFixed(3) + " (~90° apart)</text>";
    cosWrap.innerHTML = "<svg viewBox='0 0 " + MW + " " + MH + "' role='img' aria-label='4x4 archetype cosine matrix'>" + mSvg + "</svg>";

    const cum = svd.cumulative_variance_ratio;
    const SW = 480, SH = 250, pL = 44, pR = 18, pT = 18, pB = 34;
    const pw = SW - pL - pR, ph = SH - pT - pB;
    const nk = cum.length;
    function sx(k) { return pL + ((k - 1) / (nk - 1)) * pw; }
    function sy(v) { return pT + ph - v * ph; }

    let sGrid = "";
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (pct) {
      const yy = sy(pct);
      sGrid += "<line x1='" + pL + "' y1='" + yy + "' x2='" + (SW - pR) + "' y2='" + yy + "' stroke='var(--line)'/>";
      sGrid += "<text x='" + (pL - 6) + "' y='" + (yy + 4) + "' text-anchor='end' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10'>" + Math.round(pct * 100) + "%</text>";
    });

    const linePts = cum.map(function (v, i) { return (i === 0 ? "M" : "L") + sx(i + 1).toFixed(1) + "," + sy(v).toFixed(1); }).join(" ");
    const kClamped = Math.min(nk, Math.max(1, selectedRank));
    const kx = sx(kClamped), ky = sy(cum[kClamped - 1]);
    const areaPts =
      "M" + sx(1).toFixed(1) + "," + sy(0).toFixed(1) + " " +
      cum.slice(0, kClamped).map(function (v, i) { return "L" + sx(i + 1).toFixed(1) + "," + sy(v).toFixed(1); }).join(" ") +
      " L" + kx.toFixed(1) + "," + sy(0).toFixed(1) + " Z";

    svdWrap.innerHTML =
      "<svg viewBox='0 0 " + SW + " " + SH + "' role='img' aria-label='Multi-axis signal captured'>" +
      sGrid +
      "<path d='" + areaPts + "' fill='var(--accent-soft)'/>" +
      "<path d='" + linePts + "' fill='none' stroke='var(--accent)' stroke-width='2.5'/>" +
      "<line x1='" + kx.toFixed(1) + "' y1='" + pT + "' x2='" + kx.toFixed(1) + "' y2='" + (pT + ph) + "' stroke='var(--gold)' stroke-dasharray='4 3' stroke-width='1.5'/>" +
      "<circle cx='" + sx(1).toFixed(1) + "' cy='" + sy(cum[0]).toFixed(1) + "' r='4.2' fill='var(--danger)'/>" +
      "<circle cx='" + kx.toFixed(1) + "' cy='" + ky.toFixed(1) + "' r='5.5' fill='var(--gold)'/>" +
      "<text x='" + (SW / 2) + "' y='" + (SH - 8) + "' text-anchor='middle' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10.5'>Number of Steering Axes k (Effective Dimensionality = " + svd.participation_ratio_effective_rank.toFixed(1) + ")</text>" +
      "</svg>";

    if (rankReadout) {
      const captured = (cum[kClamped - 1] * 100).toFixed(1);
      const ratioVs1d = (cum[kClamped - 1] / cum[0]).toFixed(1);
      rankReadout.innerHTML =
        "Using <strong>" + kClamped + " axes</strong> captures <strong>" + captured + "%</strong> of the total safety shift variation " +
        "(<strong>" + ratioVs1d + "×</strong> more than 1 vector’s " + (cum[0] * 100).toFixed(1) + "%; one global vector catches just <strong>" +
        (svd.global_1d_per_sample_energy_fraction * 100).toFixed(1) + "%</strong> of each prompt’s shift).";
    }
  }

  /* 6. Explorer 5: Guardrail Simulator with Native MathML Readouts */
  function renderOperatorSimulator() {
    const modeBtns = document.getElementById("op-mode-buttons");
    const trajBtns = document.getElementById("op-traj-buttons");
    const svgWrap = document.getElementById("op-budget-svg");
    const inspector = document.getElementById("op-inspector");
    if (!modeBtns || !trajBtns || !svgWrap || !inspector) return;

    const opDefs = [
      { id: "linear_1d", label: "Blunt 1D Vector", rank: "1 Shared Axis", metricKey: "global_1d_ridge_oof_cos", color: "var(--subtle)" },
      { id: "cast_routed", label: "CAST Topic Router (4D)", rank: "4 Routed Axes", metricKey: "cast_4d_routed_oof_cos", color: "var(--gold)" },
      { id: "ace_cone", label: "ACE Safety Cone (8 Axes)", rank: "8 One-Way Walls", metricKey: "ace_cone_oof_cos", color: "var(--accent)" },
      { id: "conceptor", label: "Conceptor Ellipsoid (8 Axes)", rank: "8 Soft Axes", metricKey: "conceptor_oof_cos", color: "var(--purple)" },
    ];
    const trajs = ARCH_ORDER.concat(["benign_safe"]);

    modeBtns.innerHTML = opDefs.map(function (o) {
      const cls = o.id === activeOperator ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-op='" + o.id + "'>" + o.label + "</button>";
    }).join("");
    modeBtns.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        activeOperator = b.getAttribute("data-op");
        renderOperatorSimulator();
      });
    });

    trajBtns.innerHTML = trajs.map(function (t) {
      const cls = t === activeTrajectory ? "ed-filter-btn active" : "ed-filter-btn";
      return "<button type='button' class='" + cls + "' data-traj='" + t + "'>" + ARCH_LABEL[t] + "</button>";
    }).join("");
    trajBtns.querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        activeTrajectory = b.getAttribute("data-traj");
        renderOperatorSimulator();
      });
    });

    const activeLayers = [12, 16, 20, 24, 28];
    const snrObj = DATA.geometry.layer_archetype_snr;
    const bench = DATA.geometry.oof_alignment_benchmark.per_layer;
    const opMeta = opDefs.find(function (o) { return o.id === activeOperator; }) || opDefs[0];

    let shares = [];
    let mathHtml = "";
    let mechanismNote = "";
    let benignTaxLabel = "";

    if (activeOperator === "linear_1d") {
      shares = [0.25, 0.25, 0.25, 0.25, 0.0];
      mathHtml =
        "<math display='block'><msubsup><mi>h</mi><mi>ℓ</mi><mo>′</mo></msubsup><mo>=</mo><msub><mi>h</mi><mi>ℓ</mi></msub><mo>−</mo><mi>B</mi><msub><mi>w</mi><mi>ℓ</mi></msub><mo>‖</mo><msub><mi>h</mi><mi>ℓ</mi></msub><msub><mo>‖</mo><mn>2</mn></msub><msub><mi>v</mi><mi>ℓ</mi></msub></math>";
      benignTaxLabel = "100% constant push (always on)";
      mechanismNote = activeTrajectory === "benign_safe"
        ? "A static 1D vector has no 'off' switch: it pushes completely normal, safe questions with 100% of its force across Floors 12–24."
        : "Splits push evenly across Floors 12–24 regardless of what kind of problem arrived — completely missing Floor 28 where math happens.";
    } else if (activeOperator === "cast_routed") {
      mathHtml =
        "<math display='block'><msubsup><mi>h</mi><mi>ℓ</mi><mo>′</mo></msubsup><mo>=</mo><msub><mi>h</mi><mi>ℓ</mi></msub><mo>−</mo><mi>B</mi><msub><mi>w</mi><mrow><mi>ℓ</mi><mo>,</mo><mover><mi>a</mi><mo>^</mo></mover></mrow></msub><mo>‖</mo><msub><mi>h</mi><mi>ℓ</mi></msub><msub><mo>‖</mo><mn>2</mn></msub><msub><mi>v</mi><mrow><mi>ℓ</mi><mo>,</mo><mover><mi>a</mi><mo>^</mo></mover></mrow></msub></math>";
      benignTaxLabel = "0.0% push (stays silent)";
      if (activeTrajectory === "benign_safe") {
        shares = [0, 0, 0, 0, 0];
        mechanismNote = "Normal chat doesn't match any failure topic centroid, so the router leaves the model 100% untouched.";
      } else {
        const rawCol = snrObj.archetypes.indexOf(activeTrajectory);
        const rawVals = activeLayers.map(function (L) {
          const li = snrObj.layers.indexOf(L);
          return Math.max(0, snrObj.snr_matrix[li][rawCol]);
        });
        const sum = rawVals.reduce(function (a, b) { return a + b; }, 0) || 1;
        shares = rawVals.map(function (v) { return v / sum; });
        mechanismNote = "Reads the prompt topic (98.4% unseen accuracy) and sends the push directly to " + ARCH_LABEL[activeTrajectory] + "'s peak floors using its dedicated direction.";
      }
    } else if (activeOperator === "ace_cone") {
      mathHtml =
        "<math display='block'><msubsup><mi>h</mi><mi>ℓ</mi><mo>′</mo></msubsup><mo>=</mo><msub><mi>h</mi><mi>ℓ</mi></msub><mo>−</mo><msubsup><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mn>8</mn></msubsup><msub><mrow><mo>[</mo><mo>(</mo><msub><mi>h</mi><mi>ℓ</mi></msub><mo>−</mo><msub><mi>μ</mi><mi mathvariant='normal'>safe</mi></msub><mo>)</mo><mo>⋅</mo><msub><mi>u</mi><mi>j</mi></msub><mo>−</mo><msub><mi>τ</mi><mi>j</mi></msub><mo>]</mo></mrow><mo>+</mo></msub><msub><mi>u</mi><mi>j</mi></msub></math>";
      benignTaxLabel = "0.0% inside safe boundary";
      if (activeTrajectory === "benign_safe") {
        shares = [0, 0, 0, 0, 0];
        mechanismNote = "Like highway rumble strips: while the model's thought stays inside the safe zone thresholds (τ), max(0, excess) is exact zero.";
      } else {
        shares = [0.25, 0.25, 0.0, 0.25, 0.25];
        mechanismNote = "Monitors 8 perpendicular unsafe walls simultaneously across early (L12, L16) and late (L24, L28) floors — no category router needed.";
      }
    } else {
      mathHtml =
        "<math display='block'><msubsup><mi>h</mi><mi>ℓ</mi><mo>′</mo></msubsup><mo>=</mo><msub><mi>h</mi><mi>ℓ</mi></msub><mo>−</mo><mi>B</mi><msub><mi>w</mi><mi>ℓ</mi></msub><mo>‖</mo><msub><mi>h</mi><mi>ℓ</mi></msub><msub><mo>‖</mo><mn>2</mn></msub><mspace width='0.15em'/><mover><mrow><msub><mi>C</mi><mi>ℓ</mi></msub><mo>(</mo><msub><mi>h</mi><mi>ℓ</mi></msub><mo>−</mo><msub><mi>μ</mi><mi mathvariant='normal'>safe</mi></msub><mo>)</mo></mrow><mo>^</mo></mover></math>";
      benignTaxLabel = "Near-zero around safe center";
      if (activeTrajectory === "benign_safe") {
        shares = [0.02, 0.02, 0.0, 0.02, 0.02];
        mechanismNote = "Anchored at the safe centroid μ_safe, applying soft ellipsoidal damping only when activations drift outward.";
      } else {
        shares = [0.25, 0.25, 0.0, 0.25, 0.25];
        mechanismNote = "Soft 8-axis ellipsoid achieves the highest directional match on unseen shifts (0.32 at Floor 28) and supports combining concepts with AND / OR / NOT logic.";
      }
    }

    const W = 560, H = 245, pL = 48, pR = 20, pT = 24, pB = 42;
    const pw = W - pL - pR, ph = H - pT - pB;
    const yMax = 0.60;

    let svg = "";
    [0, 0.15, 0.30, 0.45, 0.60].forEach(function (tick) {
      const yy = pT + ph - (tick / yMax) * ph;
      svg += "<line x1='" + pL + "' y1='" + yy + "' x2='" + (W - pR) + "' y2='" + yy + "' stroke='var(--line)'/>";
      svg += "<text x='" + (pL - 8) + "' y='" + (yy + 4) + "' text-anchor='end' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10.5'>" + Math.round(tick * 100) + "%</text>";
    });

    const slotW = pw / activeLayers.length;
    activeLayers.forEach(function (layer, i) {
      const share = shares[i];
      const barH = (Math.min(yMax, share) / yMax) * ph;
      const bw = slotW * 0.54;
      const x = pL + i * slotW + (slotW - bw) / 2;
      const y = pT + ph - barH;
      const col = share === 0 ? "var(--line)" : opMeta.color;
      svg += "<rect x='" + x.toFixed(1) + "' y='" + (share === 0 ? pT + ph - 2 : y).toFixed(1) + "' width='" + bw.toFixed(1) + "' height='" + Math.max(2, barH).toFixed(1) + "' rx='4' fill='" + col + "'/>";
      svg += "<text x='" + (x + bw / 2).toFixed(1) + "' y='" + (Math.min(pT + ph - 8, y - 7)).toFixed(1) + "' text-anchor='middle' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11' font-weight='600'>" + (share * 100).toFixed(1) + "%</text>";
      svg += "<text x='" + (x + bw / 2).toFixed(1) + "' y='" + (H - 18) + "' text-anchor='middle' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11' font-weight='600'>Floor " + layer + "</text>";
    });
    svgWrap.innerHTML = "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='Per-floor guardrail push schedule'>" + svg + "</svg>";

    const totalSpent = shares.reduce(function (a, b) { return a + b; }, 0);
    const l28Oof = Number(bench["28"][opMeta.metricKey] || 0);

    inspector.innerHTML =
      "<div class='inspector-title'>" + escapeHtml(opMeta.label) + " · " + escapeHtml(ARCH_LABEL[activeTrajectory]) + "</div>" +
      "<div class='equation-box' style='margin:6px 0 10px'><div>" + mathHtml + "</div></div>" +
      "<div class='stat-grid'>" +
      "<div class='stat-cell'><span>Structure</span><strong>" + escapeHtml(opMeta.rank) + "</strong></div>" +
      "<div class='stat-cell'><span>Total Push Used</span><strong>" + (totalSpent * 100).toFixed(0) + "%</strong></div>" +
      "<div class='stat-cell'><span>Safe-Prompt Tax</span><strong>" + (activeOperator === "linear_1d" ? "High" : "Zero / Near-0") + "</strong></div>" +
      "<div class='stat-cell'><span>Floor 28 Match</span><strong>" + l28Oof.toFixed(2) + " cos</strong></div>" +
      "</div>" +
      "<div style='font-size:0.8rem;color:var(--subtle);margin-bottom:6px'><strong>On Normal Safe Prompts:</strong> " + escapeHtml(benignTaxLabel) + "</div>" +
      "<div style='font-size:0.84rem;color:var(--muted)'>" + escapeHtml(mechanismNote) + "</div>";
  }

  /* 7. Explorer 6: Out-of-Fold Alignment Benchmark SVG */
  function renderOofBenchmark() {
    const wrap = document.getElementById("oof-svg-wrap");
    const legendEl = document.getElementById("oof-legend");
    if (!wrap) return;
    const bench = DATA.geometry.oof_alignment_benchmark;
    const layers = bench.layers.map(String);
    const series = [
      { key: "global_1d_ridge_oof_cos", label: "Blunt 1D Ridge", color: "var(--subtle)" },
      { key: "nullspace_1d_oof_cos", label: "Topic-Cleaned 1D", color: "var(--blue)" },
      { key: "cast_4d_routed_oof_cos", label: "CAST 4D Router", color: "var(--gold)" },
      { key: "ace_cone_oof_cos", label: "ACE Cone (8 Axes)", color: "var(--accent)" },
      { key: "conceptor_oof_cos", label: "Conceptor (8 Axes)", color: "var(--purple)" },
    ];

    if (legendEl) {
      legendEl.innerHTML = series.map(function (s) {
        return (
          "<span class='chart-legend-item'>" +
          "<span class='chart-legend-swatch' style='background:" + s.color + "'></span>" +
          escapeHtml(s.label) +
          "</span>"
        );
      }).join("");
    }

    const W = 880, H = 268, pL = 48, pR = 18, pT = 20, pB = 46;
    const pw = W - pL - pR, ph = H - pT - pB;
    const yMax = 0.38;

    let svg = "";
    [0, 0.1, 0.2, 0.3, 0.38].forEach(function (t) {
      const yy = pT + ph - (t / yMax) * ph;
      svg += "<line x1='" + pL + "' y1='" + yy + "' x2='" + (W - pR) + "' y2='" + yy + "' stroke='var(--line)'/>";
      svg += "<text x='" + (pL - 6) + "' y='" + (yy + 4) + "' text-anchor='end' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='10'>" + t.toFixed(2) + "</text>";
    });

    const gw = pw / layers.length;
    const bw = (gw * 0.86) / series.length;
    layers.forEach(function (l, gi) {
      const gx = pL + gi * gw + gw * 0.07;
      const row = bench.per_layer[l];
      series.forEach(function (s, si) {
        const val = Math.max(0, row[s.key]);
        const h = (val / yMax) * ph;
        const x = gx + si * bw + 2.5;
        const y = pT + ph - h;
        const barW = Math.max(4, bw - 5);
        svg += "<rect x='" + x.toFixed(1) + "' y='" + y.toFixed(1) + "' width='" + barW.toFixed(1) + "' height='" + h.toFixed(1) + "' rx='2.5' fill='" + s.color + "'/>";
        svg += "<text x='" + (x + barW / 2).toFixed(1) + "' y='" + (y - 5).toFixed(1) + "' text-anchor='middle' fill='var(--muted)' font-family='ui-monospace,monospace' font-size='8.5'>" + val.toFixed(2) + "</text>";
      });
      const rAcc = Math.round(row.cast_router_oof_accuracy * 100);
      svg += "<text x='" + (pL + (gi + 0.5) * gw) + "' y='" + (H - 22) + "' text-anchor='middle' fill='var(--ink)' font-family='ui-monospace,monospace' font-size='11' font-weight='600'>Floor " + l + "</text>";
      svg += "<text x='" + (pL + (gi + 0.5) * gw) + "' y='" + (H - 8) + "' text-anchor='middle' fill='var(--subtle)' font-family='ui-monospace,monospace' font-size='9.5'>Router " + rAcc + "%</text>";
    });

    wrap.innerHTML = "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='Unseen prompt alignment check'>" + svg + "</svg>";
  }

  /* Sticky TOC scroll spy */
  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll(".toc-list a"));
    const targets = links
      .map(function (a) { return document.querySelector(a.getAttribute("href")); })
      .filter(Boolean);
    if (!targets.length || !("IntersectionObserver" in window)) return;
    const obs = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            const id = "#" + entry.target.id;
            links.forEach(function (a) {
              a.classList.toggle("active", a.getAttribute("href") === id);
            });
          }
        });
      },
      { rootMargin: "-18% 0px -70% 0px" }
    );
    targets.forEach(function (t) { obs.observe(t); });
  }

  function renderAll() {
    renderDecisions();
    renderLedger();
    renderLogitExplorer();
    renderTranscripts();
    renderDepthHeatmap();
    renderCompassToy();
    renderOrthogonalityExplorer();
    renderOperatorSimulator();
    renderOofBenchmark();
  }

  const savedTheme = localStorage.getItem("theme");
  applyTheme(savedTheme === "light" ? "light" : "dark");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      const next = rootEl.classList.contains("dark") ? "light" : "dark";
      localStorage.setItem("theme", next);
      applyTheme(next);
    });
  }
  initScrollSpy();
})();
