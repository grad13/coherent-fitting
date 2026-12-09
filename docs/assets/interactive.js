/* Coherent Fitting Companion Website — Interactive Symbol Highlighting,
 * Glossary Tooltips, and Live Search/Filter Utilities.
 * Zero external dependencies; strict 5-color palette (#FFFFFF, #000000, #1e90ff, #e41a1c, #059669).
 */
(function () {
  "use strict";

  const SYMBOLS = {
    tau: {
      label: "Cancellation Tension  τₖ(a)",
      desc: "Measures redundant-unit cancellation on a same-function fiber (τₖ ≥ 1/k). Pinched near 1/k by finite-step EoS & holonomy, then released notch by notch by CE margins.",
      href: "ch1-multistage.html",
      chapter: "Ch.1 (Sec. 2.1) & Ch.5 (Sec. 2.5)"
    },
    M: {
      label: "Cross-Hessian  M = Dₓ g_θ",
      desc: "Mixed parameter–input derivative coupling weight gradients to input geometry. On symmetric strata F_{π_s}, stableRank(M) stays width-independent while sample-indexed gradient rank blows up upon memorization.",
      href: "ch2-cross-hessian-eos.html",
      chapter: "Ch.2 (Sec. 2.2)"
    },
    Htheta: {
      label: "Parameter Curvature  H_θ / λ_max",
      desc: "Parameter-space Hessian / Gauss–Newton curvature. Bounded by the 2/η Edge-of-Stability ceiling and locked onto u₁(M) along singular valleys.",
      href: "ch2-cross-hessian-eos.html",
      chapter: "Ch.1–2 (Sec. 2.1–2.2)"
    },
    LU: {
      label: "Weighted Data Laplacian  L_U",
      desc: "Label-free operator induced by U(x) = −log p(x) and its Kron harmonic reduction L_U^eff. Supplies the intra-valley spectral gap suppressing incoherent fluctuations.",
      href: "ch4-data-geometry.html",
      chapter: "Ch.4 (Sec. 2.4)"
    },
    Fpi: {
      label: "Kronecker Stratum  F_π / Fiber F(f)",
      desc: "Nested symmetric subspace where replicated units share features. Near-minimal τₖ ≈ 1/k traps trajectories in a tubular neighborhood of F_{π_s}.",
      href: "ch1-multistage.html",
      chapter: "Ch.1 (Sec. 2.1)"
    },
    comm: {
      label: "Discrete Holonomy  [T_{B₁}, T_{B₂}]",
      desc: "Exact finite-step mini-batch commutator (zero when B₁ = B₂). Across the finite non-catapult window η < η_cat, its curl amplifies as η⁴ τₖ³, tightening τₖ contraction to O(η⁻⁴/³) at fixed C_max alongside EoS O(η⁻¹).",
      href: "ch3-discrete-holonomy.html",
      chapter: "Ch.3 (Sec. 2.3)"
    },
    eta: {
      label: "Finite Step Size  η > 0",
      desc: "Within the non-exploding window 0 < η < η_cat, sets the 2/η Edge-of-Stability wall and drives O(η⁻⁴/³) holonomy pinching; both vanish in gradient flow (η → 0).",
      href: "ch5-coherent-fitting.html",
      chapter: "Ch.1, Ch.3 & Ch.5"
    },
    Jx: {
      label: "Input Sensitivity  J_x / σ₁(M)",
      desc: "Input-space Jacobian sensitivity controlled via the Cross-Hessian Schur complement without explicit Jacobian penalties; spikes upon noisy-label memorization.",
      href: "ch2-cross-hessian-eos.html",
      chapter: "Ch.2 & Ch.5"
    }
  };

  function classifyMath(tex) {
    const t = tex.replace(/\s+/g, " ").trim();
    if (!t || t.length > 72) return null;
    if (/\\tau(_\{?[k2s]\}?|\b)/.test(t)) return "tau";
    if (/\[T_\{?B_?1\}?,\s*T_\{?B_?2\}?\]|\\bS_[0-4]\b|\bS_[0-4]\b/.test(t)) return "comm";
    if (/\\mathcal\{L\}_U|L_U(\^|\\mathrm|\b)|U\(x\)/.test(t)) return "LU";
    if (/\\mathrm\{stableRank\}\(M\)|D_x\s*g_\\theta|\\sigma_1\(M\)|^M(_W|_w)?$/.test(t)) return "M";
    if (/H_\\theta|H_W|\\lambda_\{?\\max\}?/.test(t)) return "Htheta";
    if (/F_\{?\\pi|F_\\pi|\\mathcal\{F\}\(f\)|\\mathcal\{A\}_/.test(t)) return "Fpi";
    if (/J_x/.test(t)) return "Jx";
    if (/2\/\\eta|^\\eta(\s*[><=]|$)/.test(t)) return "eta";
    return null;
  }

  let activeSym = null;
  let tooltipEl = null;
  let highlightEnabled = true;

  function ensureTooltip() {
    if (tooltipEl) return tooltipEl;
    tooltipEl = document.createElement("div");
    tooltipEl.id = "sym-tooltip";
    tooltipEl.setAttribute("role", "tooltip");
    tooltipEl.style.display = "none";
    document.body.appendChild(tooltipEl);
    return tooltipEl;
  }

  function clearHighlight() {
    if (activeSym) {
      document.querySelectorAll('.sym-token[data-sym="' + activeSym + '"]').forEach(function (el) {
        el.classList.remove("is-active");
      });
      activeSym = null;
    }
    if (tooltipEl) tooltipEl.style.display = "none";
  }

  function activateSymbol(sym, anchorEl) {
    if (!highlightEnabled || !SYMBOLS[sym]) return;
    if (activeSym && activeSym !== sym) clearHighlight();
    activeSym = sym;
    document.querySelectorAll('.sym-token[data-sym="' + sym + '"]').forEach(function (el) {
      el.classList.add("is-active");
    });
    const info = SYMBOLS[sym];
    const tip = ensureTooltip();
    tip.innerHTML =
      '<div class="sym-tip-head">' + info.label + '</div>' +
      '<div class="sym-tip-body">' + info.desc + '</div>' +
      '<div class="sym-tip-foot">See: <a href="' + info.href + '">' + info.chapter + '</a></div>';
    tip.style.display = "block";
    const rect = anchorEl.getBoundingClientRect();
    const tw = tip.offsetWidth || 290;
    const th = tip.offsetHeight || 96;
    let left = rect.left + window.scrollX;
    if (left + tw > window.scrollX + window.innerWidth - 16) {
      left = Math.max(12, window.scrollX + window.innerWidth - tw - 16);
    }
    let top = rect.top + window.scrollY - th - 10;
    if (top < window.scrollY + 60) {
      top = rect.bottom + window.scrollY + 10;
    }
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }

  function initSymbolHighlighting() {
    const nodes = document.querySelectorAll(".katex");
    let count = 0;
    nodes.forEach(function (kn) {
      if (kn.closest("svg") || kn.closest("h1") || kn.classList.contains("sym-token")) return;
      const ann = kn.querySelector('annotation[encoding="application/x-tex"]');
      if (!ann) return;
      const sym = classifyMath(ann.textContent || "");
      if (!sym) return;
      kn.classList.add("sym-token");
      kn.setAttribute("data-sym", sym);
      kn.setAttribute("tabindex", "0");
      kn.addEventListener("mouseenter", function () { activateSymbol(sym, kn); });
      kn.addEventListener("focus", function () { activateSymbol(sym, kn); });
      kn.addEventListener("mouseleave", function () {
        setTimeout(function () {
          if (tooltipEl && tooltipEl.matches(":hover")) return;
          clearHighlight();
        }, 120);
      });
      kn.addEventListener("blur", clearHighlight);
      count += 1;
    });

    if (count > 0) {
      const tip = ensureTooltip();
      tip.addEventListener("mouseleave", clearHighlight);
      if (!document.getElementById("sym-toggle-btn")) {
        const btn = document.createElement("button");
        btn.id = "sym-toggle-btn";
        btn.type = "button";
        btn.className = "sym-toggle-btn";
        btn.title = "Hover any key math symbol to highlight all occurrences and inspect its definition";
        btn.textContent = "Symbol Hover: ON";
        btn.addEventListener("click", function () {
          highlightEnabled = !highlightEnabled;
          btn.textContent = highlightEnabled ? "Symbol Hover: ON" : "Symbol Hover: OFF";
          btn.classList.toggle("is-off", !highlightEnabled);
          if (!highlightEnabled) clearHighlight();
        });
        document.body.appendChild(btn);
      }
    }
  }

  function initLiveFilters() {
    document.querySelectorAll("[data-filter-input]").forEach(function (input) {
      const targetSel = input.getAttribute("data-filter-input");
      const statusSel = input.getAttribute("data-filter-status");
      const container = document.querySelector(targetSel);
      if (!container) return;
      const statusEl = statusSel ? document.querySelector(statusSel) : null;
      let activeTag = "all";

      function apply() {
        const q = (input.value || "").trim().toLowerCase();
        const items = container.querySelectorAll("[data-filter-item]");
        let shown = 0;
        items.forEach(function (it) {
          const tags = (it.getAttribute("data-tags") || "").toLowerCase();
          const txt = (it.textContent || "").toLowerCase();
          const tagOk = activeTag === "all" || tags.indexOf(activeTag) !== -1;
          const qOk = !q || txt.indexOf(q) !== -1;
          const ok = tagOk && qOk;
          it.style.display = ok ? "" : "none";
          if (ok) shown += 1;
        });
        if (statusEl) {
          statusEl.textContent = "Showing " + shown + " / " + items.length;
        }
      }

      input.addEventListener("input", apply);
      const bar = input.closest(".search-toolbar");
      if (bar) {
        bar.querySelectorAll("[data-filter-tag]").forEach(function (btn) {
          btn.addEventListener("click", function () {
            activeTag = (btn.getAttribute("data-filter-tag") || "all").toLowerCase();
            bar.querySelectorAll("[data-filter-tag]").forEach(function (b) {
              b.classList.toggle("is-active", b === btn);
            });
            apply();
          });
        });
      }
      apply();
    });
  }

  window.initCoherentInteractive = function () {
    initSymbolHighlighting();
    initLiveFilters();
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      initLiveFilters();
      initTauSimulator();
      initEtaRatchetSimulator();
    });
  } else {
    initLiveFilters();
    initTauSimulator();
    initEtaRatchetSimulator();
    initAutoOpenRefs();
  }

  /* ========================================================================
   * Interactive Simulator 1: Cancellation Tension tau_2(a) Fiber & EoS Ceiling
   * ======================================================================== */
  function initTauSimulator() {
    const root = document.getElementById("sim-tau-fiber");
    if (!root) return;
    const aSlider = root.querySelector("#sim-a1");
    const etaSlider = root.querySelector("#sim-eta");
    const svg = root.querySelector("#sim-tau-svg");
    const outA = root.querySelector("#sim-a1-val");
    const outEta = root.querySelector("#sim-eta-val");
    const stTau = root.querySelector("#sim-stat-tau");
    const stLam = root.querySelector("#sim-stat-lam");
    const stCeil = root.querySelector("#sim-stat-ceil");
    const stState = root.querySelector("#sim-stat-state");

    const baseLambda = 18.0; // narrow-network base curvature

    function render() {
      const a1 = parseFloat(aSlider.value);
      const a2 = 1.0 - a1;
      const eta = parseFloat(etaSlider.value);
      const tau2 = a1 * a1 + a2 * a2;
      const lam = baseLambda * tau2;
      const ceil = 2.0 / eta;
      const ratio = lam / ceil;

      outA.innerHTML = "<i>a</i><sub>1</sub> = " + a1.toFixed(2) + ", <i>a</i><sub>2</sub> = " + a2.toFixed(2);
      outEta.innerHTML = "<i>&eta;</i> = " + eta.toFixed(3);
      stTau.textContent = tau2.toFixed(2) + " (min 0.50)";
      stLam.textContent = lam.toFixed(1);
      stCeil.textContent = ceil.toFixed(1);

      if (Math.abs(a1 - 0.5) < 0.03) {
        stState.innerHTML = "Kronecker Point (Minimal <i>&tau;</i><sub>2</sub>)";
        stState.className = "sim-stat-v is-green";
      } else if (ratio <= 1.0) {
        stState.textContent = "Inside EoS Ball (Stable)";
        stState.className = "sim-stat-v is-blue";
      } else {
        stState.innerHTML = "Breaches 2/<i>&eta;</i> &rarr; Pinched Back!";
        stState.className = "sim-stat-v is-red";
      }

      // Draw two-panel SVG: Left = invariant function f(x), Right = tau_2(a) parabola & 2/eta ceiling
      const W = 720, H = 205;
      // Left panel (x: 38..310, y: 24..168): f(x) = tanh(1.4 x) invariant, plus unit outputs a1*h(x) and a2*h(x)
      const lx0 = 40, lx1 = 310, ly0 = 24, ly1 = 166;
      const lmy = (ly0 + ly1) / 2;
      let fPts = [], u1Pts = [], u2Pts = [];
      for (let i = 0; i <= 40; i++) {
        const u = -2.2 + (4.4 * i) / 40;
        const px = lx0 + ((u + 2.2) / 4.4) * (lx1 - lx0);
        const h = Math.tanh(1.3 * u);
        const pyF = lmy - h * 46;
        const py1 = lmy - Math.max(-1.45, Math.min(1.45, a1 * h)) * 46;
        const py2 = lmy - Math.max(-1.45, Math.min(1.45, a2 * h)) * 46;
        fPts.push(px.toFixed(1) + "," + pyF.toFixed(1));
        u1Pts.push(px.toFixed(1) + "," + py1.toFixed(1));
        u2Pts.push(px.toFixed(1) + "," + py2.toFixed(1));
      }

      // Right panel (x: 390..695, y: 24..166): parabola lambda = baseLambda * (a1^2 + (1-a1)^2) for a1 in [-0.5, 2.5]
      const rx0 = 395, rx1 = 695, ry0 = 24, ry1 = 166;
      const maxLam = 180.0;
      function mapRx(v) { return rx0 + ((v + 0.5) / 3.0) * (rx1 - rx0); }
      function mapRy(v) { return ry1 - Math.min(1.0, Math.max(0.0, v / maxLam)) * (ry1 - ry0); }

      let pPts = [];
      for (let i = 0; i <= 60; i++) {
        const av = -0.5 + (3.0 * i) / 60;
        const lv = baseLambda * (av * av + (1 - av) * (1 - av));
        pPts.push(mapRx(av).toFixed(1) + "," + mapRy(lv).toFixed(1));
      }
      const cyCeil = mapRy(ceil);
      const curX = mapRx(a1);
      const curY = mapRy(lam);
      const dotCol = ratio > 1.0 ? "#e41a1c" : (Math.abs(a1 - 0.5) < 0.03 ? "#059669" : "#1e90ff");

      const mi = function (s) { return '<tspan font-style="italic" font-weight="400">' + s + '</tspan>'; };
      const sub = function (s) { return '<tspan dy="2.5" font-size="78%" font-weight="400">' + s + '</tspan><tspan dy="-2.5">&#8203;</tspan>'; };
      const sup = function (s) { return '<tspan dy="-3.5" font-size="72%" font-weight="400">' + s + '</tspan><tspan dy="3.5">&#8203;</tspan>'; };

      svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      svg.innerHTML =
        '<rect width="' + W + '" height="' + H + '" fill="#FFFFFF"/>' +
        // Left panel frame
        '<text x="175" y="15" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">1. Represented Function ' + mi("f") + '(' + mi("x") + ') = ' + mi("a") + sub("1") + mi("h") + '(' + mi("x") + ') + ' + mi("a") + sub("2") + mi("h") + '(' + mi("x") + ')</text>' +
        '<rect x="' + lx0 + '" y="' + ly0 + '" width="' + (lx1 - lx0) + '" height="' + (ly1 - ly0) + '" fill="#FFFFFF" stroke="#000000" stroke-width="1"/>' +
        '<line x1="' + lx0 + '" y1="' + lmy + '" x2="' + lx1 + '" y2="' + lmy + '" stroke="#000000" stroke-opacity="0.18" stroke-dasharray="3,2"/>' +
        '<polyline points="' + u1Pts.join(" ") + '" fill="none" stroke="#1e90ff" stroke-width="1.3" stroke-dasharray="4,2.5"/>' +
        '<polyline points="' + u2Pts.join(" ") + '" fill="none" stroke="#e41a1c" stroke-width="1.3" stroke-dasharray="4,2.5"/>' +
        '<polyline points="' + fPts.join(" ") + '" fill="none" stroke="#000000" stroke-width="2.3"/>' +
        '<text x="' + (lx0 + 8) + '" y="' + (ly0 + 15) + '" font-size="10.5" font-weight="700" fill="#000000">' + mi("f") + '(' + mi("x") + '): IDENTICAL (&#916;' + mi("f") + ' = 0)</text>' +
        '<text x="' + (lx0 + 8) + '" y="' + (ly1 - 8) + '" font-size="10" fill="#1e90ff">--- ' + mi("a") + sub("1") + mi("h") + '(' + mi("x") + ')</text>' +
        '<text x="' + (lx0 + 72) + '" y="' + (ly1 - 8) + '" font-size="10" fill="#e41a1c">--- ' + mi("a") + sub("2") + mi("h") + '(' + mi("x") + ')</text>' +
        '<text x="175" y="185" text-anchor="middle" font-size="10.5" fill="#000000">Input ' + mi("x") + ' (units cancel identically for all ' + mi("a") + sub("1") + ' + ' + mi("a") + sub("2") + ' = 1)</text>' +
        // Right panel frame
        '<text x="545" y="15" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">2. Curvature ' + mi("&#955;") + sub("max") + ' &#8733; ' + mi("&#964;") + sub("2") + '(' + mi("a") + ') vs. EoS Ceiling 2/' + mi("&#951;") + '</text>' +
        '<rect x="' + rx0 + '" y="' + ry0 + '" width="' + (rx1 - rx0) + '" height="' + (ry1 - ry0) + '" fill="#FFFFFF" stroke="#000000" stroke-width="1"/>' +
        // EoS ceiling
        '<line x1="' + rx0 + '" y1="' + cyCeil.toFixed(1) + '" x2="' + rx1 + '" y2="' + cyCeil.toFixed(1) + '" stroke="#e41a1c" stroke-width="1.5" stroke-dasharray="5,3"/>' +
        '<text x="' + (rx0 + 6) + '" y="' + Math.max(ry0 + 12, cyCeil - 5).toFixed(1) + '" text-anchor="start" font-size="10.5" font-weight="700" fill="#e41a1c">EoS ceiling 2/' + mi("&#951;") + ' = ' + ceil.toFixed(0) + '</text>' +
        // Kronecker minimum guide
        '<line x1="' + mapRx(0.5).toFixed(1) + '" y1="' + ry0 + '" x2="' + mapRx(0.5).toFixed(1) + '" y2="' + ry1 + '" stroke="#059669" stroke-width="1" stroke-dasharray="2,2"/>' +
        '<text x="' + (mapRx(0.5) + 5).toFixed(1) + '" y="' + (ry0 + 14) + '" font-size="10" font-weight="700" fill="#059669">' + mi("a") + sup("K") + ' = (0.5, 0.5)</text>' +
        // Parabola
        '<polyline points="' + pPts.join(" ") + '" fill="none" stroke="#1e90ff" stroke-width="2.1"/>' +
        // Active dot
        '<circle cx="' + curX.toFixed(1) + '" cy="' + curY.toFixed(1) + '" r="5.5" fill="' + dotCol + '" stroke="#FFFFFF" stroke-width="1.5"/>' +
        '<text x="545" y="185" text-anchor="middle" font-size="10.5" fill="#000000">Fiber coordinate ' + mi("a") + sub("1") + ' (' + mi("a") + sub("2") + ' = 1 &#8722; ' + mi("a") + sub("1") + ')</text>';
    }

    aSlider.addEventListener("input", render);
    etaSlider.addEventListener("input", render);
    render();
  }

  /* ========================================================================
   * Interactive Simulator 2: Finite-Step eta Ratchet Explorer (Real exp144 Data)
   * ======================================================================== */
  function initEtaRatchetSimulator() {
    const root = document.getElementById("sim-eta-ratchet");
    if (!root) return;
    const slider = root.querySelector("#sim-eta-idx");
    const svg = root.querySelector("#sim-eta-svg");
    const outEta = root.querySelector("#sim-eta-lbl");
    const stEos = root.querySelector("#sim-r-eos");
    const stTau = root.querySelector("#sim-r-tau");
    const stC100 = root.querySelector("#sim-r-c100");
    const stReg = root.querySelector("#sim-r-reg");

    // Real 5-seed exp144 Part C measurements (W=64 PlainCNN3 ReLU, CIFAR-100 N=4000, wd=0)
    const pts = [
      { eta: 0.005, eos: 0.010, tau: 0.858, c2: 0.651, c20: 0.146, c100: 0.032, reg: "Near-Flow Stall (η → 0)", cls: "is-red" },
      { eta: 0.015, eos: 0.172, tau: 0.713, c2: 0.697, c20: 0.220, c100: 0.083, reg: "Sub-EoS Transition", cls: "is-blue" },
      { eta: 0.040, eos: 0.702, tau: 0.647, c2: 0.733, c20: 0.281, c100: 0.143, reg: "EoS Pinch Sweet Spot", cls: "is-green" },
      { eta: 0.080, eos: 0.917, tau: 0.672, c2: 0.745, c20: 0.308, c100: 0.175, reg: "EoS Pinch & Stage Unlock", cls: "is-green" },
      { eta: 0.150, eos: 1.388, tau: 0.740, c2: 0.752, c20: 0.320, c100: 0.191, reg: "Super-EoS (τ₂ Rebounds)", cls: "is-blue" }
    ];

    function render() {
      const idx = parseInt(slider.value, 10) || 0;
      const p = pts[idx];
      outEta.textContent = "η = " + p.eta.toFixed(3);
      stEos.textContent = p.eos.toFixed(3);
      stTau.textContent = p.tau.toFixed(3);
      stC100.textContent = (p.c100 * 100).toFixed(1) + "%";
      stReg.textContent = p.reg;
      stReg.className = "sim-stat-v " + p.cls;

      const W = 720, H = 195;
      const mi2 = function (s) { return '<tspan font-style="italic" font-weight="400">' + s + '</tspan>'; };
      const sub2 = function (s) { return '<tspan dy="2.5" font-size="78%" font-weight="400">' + s + '</tspan><tspan dy="-2.5">&#8203;</tspan>'; };
      // Left: Bar comparison of 3-level test accuracy (C=2, C=20, C=100) + aligned tau_2
      const bars = [
        { lbl: "Aligned " + mi2("&#964;") + sub2("2"), val: p.tau, max: 1.0, col: "#e41a1c", txt: p.tau.toFixed(3) },
        { lbl: mi2("C") + " = 2 Acc", val: p.c2, max: 1.0, col: "#000000", txt: (p.c2 * 100).toFixed(1) + "%" },
        { lbl: mi2("C") + " = 20 Acc", val: p.c20, max: 1.0, col: "#059669", txt: (p.c20 * 100).toFixed(1) + "%" },
        { lbl: mi2("C") + " = 100 Acc", val: p.c100, max: 1.0, col: "#1e90ff", txt: (p.c100 * 100).toFixed(1) + "%" }
      ];
      let barSvg = "";
      bars.forEach(function (b, i) {
        const bx = 42 + i * 74;
        const bh = Math.round((b.val / b.max) * 116);
        const by = 152 - bh;
        barSvg +=
          '<rect x="' + bx + '" y="' + by + '" width="44" height="' + bh + '" fill="' + b.col + '" rx="2"/>' +
          '<text x="' + (bx + 22) + '" y="' + (by - 5) + '" text-anchor="middle" font-size="10.5" font-weight="700" fill="' + b.col + '">' + b.txt + '</text>' +
          '<text x="' + (bx + 22) + '" y="168" text-anchor="middle" font-size="10" font-weight="600" fill="#000000">' + b.lbl + '</text>';
      });

      // Right: U-shaped tau_2 curve across the 5 eta points
      const rx0 = 395, rx1 = 695, ry0 = 28, ry1 = 152;
      function mx(i) { return rx0 + 22 + (i / 4) * (rx1 - rx0 - 44); }
      function myTau(v) { return ry1 - ((v - 0.5) / 0.45) * (ry1 - ry0); }
      let tPts = pts.map(function (q, i) { return mx(i).toFixed(1) + "," + myTau(q.tau).toFixed(1); });
      let dots = pts.map(function (q, i) {
        const active = i === idx;
        return '<circle cx="' + mx(i).toFixed(1) + '" cy="' + myTau(q.tau).toFixed(1) + '" r="' + (active ? 6 : 3.5) + '" fill="' + (active ? "#e41a1c" : "#FFFFFF") + '" stroke="#e41a1c" stroke-width="1.8"/>' +
               '<text x="' + mx(i).toFixed(1) + '" y="168" text-anchor="middle" font-size="9.5" font-weight="' + (active ? "700" : "400") + '" fill="#000000">' + q.eta + '</text>';
      }).join("");

      svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      svg.innerHTML =
        '<rect width="' + W + '" height="' + H + '" fill="#FFFFFF"/>' +
        '<text x="180" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">Measured ' + mi2("&#964;") + sub2("2") + ' &amp; 3-Level Accuracy (exp144, 5 seeds)</text>' +
        '<line x1="28" y1="152" x2="340" y2="152" stroke="#000000" stroke-width="1"/>' +
        barSvg +
        '<text x="545" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="#000000">Finite-' + mi2("&#951;") + ' ' + mi2("&#964;") + sub2("2") + ' Pinch Valley (Lower = Tighter Gate)</text>' +
        '<rect x="' + rx0 + '" y="' + ry0 + '" width="' + (rx1 - rx0) + '" height="' + (ry1 - ry0) + '" fill="#FFFFFF" stroke="#000000" stroke-width="1"/>' +
        '<line x1="' + rx0 + '" y1="' + myTau(0.5).toFixed(1) + '" x2="' + rx1 + '" y2="' + myTau(0.5).toFixed(1) + '" stroke="#059669" stroke-dasharray="3,2"/>' +
        '<text x="' + (rx1 - 5) + '" y="' + (myTau(0.5) - 4).toFixed(1) + '" text-anchor="end" font-size="9.5" font-weight="700" fill="#059669">Symmetric floor ' + mi2("&#964;") + sub2("2") + ' = 0.50</text>' +
        '<polyline points="' + tPts.join(" ") + '" fill="none" stroke="#e41a1c" stroke-width="2"/>' +
        dots +
        '<text x="545" y="186" text-anchor="middle" font-size="10.5" fill="#000000">Step size ' + mi2("&#951;") + ' (log-spaced exp144 Part C sweep, wd = 0)</text>';
    }

    slider.addEventListener("input", render);
    render();
  }

  function initAutoOpenRefs() {
    document.addEventListener("click", function (ev) {
      const a = ev.target.closest('a[href^="#ref-"], a[href="#references"]');
      if (!a) return;
      const det = document.getElementById("references");
      if (det && det.tagName === "DETAILS") det.open = true;
    });
    if (location.hash && (location.hash.startsWith("#ref-") || location.hash === "#references")) {
      const det = document.getElementById("references");
      if (det && det.tagName === "DETAILS") det.open = true;
    }
  }

  const origInit = window.initCoherentInteractive;
  window.initCoherentInteractive = function () {
    if (typeof origInit === "function") origInit();
    initTauSimulator();
    initEtaRatchetSimulator();
    initAutoOpenRefs();
  };
})();
