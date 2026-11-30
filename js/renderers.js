(function (global) {
  "use strict";

  const SAMDemo = (global.SAMDemo = global.SAMDemo || {});

  function getThemeColors() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
      isDark,
      bg: isDark ? "#0f172a" : "#ffffff",
      surfaceAlt: isDark ? "#1b2640" : "#f1f5f9",
      text: isDark ? "#e2e8f0" : "#1e293b",
      muted: isDark ? "#94a3b8" : "#64748b",
      grid: isDark ? "rgba(226,232,240,0.12)" : "rgba(15,23,42,0.10)",
      sgd: isDark ? "#fb7185" : "#d92d20",
      sam: isDark ? "#22d3ee" : "#0284c7",
      second: isDark ? "#fbbf24" : "#d97706",
      adv: "#f97316",
      ballFill: isDark ? "rgba(56, 189, 248, 0.16)" : "rgba(2, 132, 199, 0.14)",
      ballStroke: isDark ? "#7dd3fc" : "#0369a1",
    };
  }

  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function viridisColor(t) {
    const u = Math.max(0, Math.min(1, t));
    // Smooth perceptual blue-teal-yellow palette
    const r = Math.round(255 * Math.min(1, Math.max(0, -0.35 + 1.55 * u * u)));
    const g = Math.round(255 * Math.min(1, Math.max(0, 0.08 + 0.88 * u)));
    const b = Math.round(255 * Math.min(1, Math.max(0, 0.38 + 0.45 * Math.sin(Math.PI * (0.2 + 0.7 * u)) - 0.55 * u * u)));
    return [r, g, b];
  }

  // Offscreen cached contour bitmap for Tab 1
  let contourCacheKey = "";
  let contourOffscreen = null;

  function getContourImage(land, keyName, w, h) {
    const key = `${keyName}_${w}x${h}`;
    if (contourCacheKey === key && contourOffscreen) return contourOffscreen;

    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    const img = octx.createImageData(w, h);
    const data = img.data;

    const [x0, x1] = land.xlim;
    const [y0, y1] = land.ylim;
    const losses = new Float32Array(w * h);
    let minL = Infinity;
    let maxL = -Infinity;

    for (let py = 0; py < h; py++) {
      const wy = y1 - (py / (h - 1)) * (y1 - y0);
      for (let px = 0; px < w; px++) {
        const wx = x0 + (px / (w - 1)) * (x1 - x0);
        const l = land.eval(wx, wy).loss;
        losses[py * w + px] = l;
        if (l < minL) minL = l;
        if (l > maxL) maxL = l;
      }
    }

    const logSpan = Math.log1p(Math.max(1e-6, maxL - minL));
    for (let i = 0; i < w * h; i++) {
      const val = Math.log1p(Math.max(0, losses[i] - minL)) / logSpan;
      // Draw crisp iso-contour bands
      const band = Math.abs(((val * 16) % 1) - 0.5);
      const rgb = viridisColor(val);
      const darkBand = band < 0.045 ? 0.84 : 1.0;
      const idx = i * 4;
      data[idx] = Math.round(rgb[0] * darkBand);
      data[idx + 1] = Math.round(rgb[1] * darkBand);
      data[idx + 2] = Math.round(rgb[2] * darkBand);
      data[idx + 3] = 225;
    }
    octx.putImageData(img, 0, 0);
    contourCacheKey = key;
    contourOffscreen = off;
    return off;
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, width = 2.4, headLen = 9) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 2) return;
    const ang = Math.atan2(dy, dx);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    const hl = Math.min(headLen, len * 0.45);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - hl * Math.cos(ang - Math.PI / 6), y2 - hl * Math.sin(ang - Math.PI / 6));
    ctx.lineTo(x2 - hl * Math.cos(ang + Math.PI / 6), y2 - hl * Math.sin(ang + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawLpBall(ctx, toPxX, toPxY, cx, cy, rho, normType, fill, stroke) {
    ctx.save();
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    if (normType === "inf") {
      const xA = toPxX(cx - rho), xB = toPxX(cx + rho);
      const yA = toPxY(cy + rho), yB = toPxY(cy - rho);
      ctx.rect(xA, yA, xB - xA, yB - yA);
    } else if (normType === "1") {
      ctx.moveTo(toPxX(cx + rho), toPxY(cy));
      ctx.lineTo(toPxX(cx), toPxY(cy + rho));
      ctx.lineTo(toPxX(cx - rho), toPxY(cy));
      ctx.lineTo(toPxX(cx), toPxY(cy - rho));
      ctx.closePath();
    } else {
      const rx = Math.abs(toPxX(cx + rho) - toPxX(cx));
      const ry = Math.abs(toPxY(cy + rho) - toPxY(cy));
      ctx.ellipse(toPxX(cx), toPxY(cy), rx, ry, 0, 0, 2 * Math.PI);
    }
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // ===========================================================================
  // TAB 1 RENDERERS
  // ===========================================================================
  function renderTab1Contour(canvas, sim, state) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    const land = sim.land;
    const [x0, x1] = land.xlim;
    const [y0, y1] = land.ylim;

    const toPxX = (wx) => ((wx - x0) / (x1 - x0)) * w;
    const toPxY = (wy) => ((y1 - wy) / (y1 - y0)) * h;

    ctx.clearRect(0, 0, w, h);
    const bgImg = getContourImage(land, state.landscape, w, h);
    ctx.drawImage(bgImg, 0, 0, w, h);

    // Subtle axes
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 1;
    if (x0 < 0 && x1 > 0) {
      ctx.beginPath(); ctx.moveTo(toPxX(0), 0); ctx.lineTo(toPxX(0), h); ctx.stroke();
    }
    if (y0 < 0 && y1 > 0) {
      ctx.beginPath(); ctx.moveTo(0, toPxY(0)); ctx.lineTo(w, toPxY(0)); ctx.stroke();
    }

    const tEnd = Math.min(state.step, sim.sam.length - 1);

    // Optional 2nd order SAM trajectory
    if (state.showSecondOrder) {
      ctx.save();
      ctx.strokeStyle = tc.second;
      ctx.lineWidth = 2.4;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      for (let i = 0; i <= tEnd; i++) {
        const pt = sim.sam2nd[i];
        if (i === 0) ctx.moveTo(toPxX(pt.x), toPxY(pt.y));
        else ctx.lineTo(toPxX(pt.x), toPxY(pt.y));
      }
      ctx.stroke();
      ctx.restore();
    }

    // SGD trajectory
    ctx.save();
    ctx.strokeStyle = "#ff4d4f";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let i = 0; i <= tEnd; i++) {
      const pt = sim.sgd[i];
      if (i === 0) ctx.moveTo(toPxX(pt.x), toPxY(pt.y));
      else ctx.lineTo(toPxX(pt.x), toPxY(pt.y));
    }
    ctx.stroke();
    ctx.restore();

    // SAM trajectory
    ctx.save();
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    for (let i = 0; i <= tEnd; i++) {
      const pt = sim.sam[i];
      if (i === 0) ctx.moveTo(toPxX(pt.x), toPxY(pt.y));
      else ctx.lineTo(toPxX(pt.x), toPxY(pt.y));
    }
    ctx.stroke();
    ctx.restore();

    // Current perturbation ball around SAM w_t
    const curSam = sim.sam[tEnd];
    const curSgd = sim.sgd[tEnd];
    drawLpBall(ctx, toPxX, toPxY, curSam.x, curSam.y, state.rho, state.normType, "rgba(255,255,255,0.16)", "#ffffff");

    // w_0 start marker
    const s0 = sim.sam[0];
    ctx.fillStyle = "#facc15";
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(toPxX(s0.x), toPxY(s0.y), 5.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();

    // Current SGD & SAM dots + w_adv
    ctx.fillStyle = "#ff4d4f";
    ctx.beginPath(); ctx.arc(toPxX(curSgd.x), toPxY(curSgd.y), 6.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();

    ctx.fillStyle = "#22d3ee";
    ctx.beginPath(); ctx.arc(toPxX(curSam.x), toPxY(curSam.y), 6.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();

    ctx.fillStyle = tc.adv;
    ctx.beginPath(); ctx.arc(toPxX(curSam.advX), toPxY(curSam.advY), 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();

    // Labels for Sharp / Flat on manifold
    ctx.font = "bold 11px sans-serif";
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    if (state.landscape === "manifold") {
      ctx.fillText("Vùng NHỌN (Sharp)", 12, 20);
      ctx.fillText("Thung lũng PHẲNG (Flat)", w - 148, 20);
    } else if (state.landscape === "doublewell") {
      ctx.fillText("Hố nhọn", 26, 20);
      ctx.fillText("Hố rộng phẳng", w - 95, 20);
    }
  }

  function renderTab1Zoom(canvas, sim, state) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    const land = sim.land;
    const tEnd = Math.min(state.step, sim.sam.length - 1);
    const r = sim.sam[tEnd];

    const span = Math.max(state.rho * 2.15, 0.65);
    const x0 = r.x - span, x1 = r.x + span;
    const y0 = r.y - span * (h / w), y1 = r.y + span * (h / w);
    const toPxX = (wx) => ((wx - x0) / (x1 - x0)) * w;
    const toPxY = (wy) => ((y1 - wy) / (y1 - y0)) * h;

    ctx.clearRect(0, 0, w, h);

    // Local contour background (fast 90x60 grid)
    const gw = 84, gh = 60;
    const off = document.createElement("canvas");
    off.width = gw; off.height = gh;
    const octx = off.getContext("2d");
    const img = octx.createImageData(gw, gh);
    const vals = new Float32Array(gw * gh);
    let minL = Infinity, maxL = -Infinity;
    for (let py = 0; py < gh; py++) {
      const wy = y1 - (py / (gh - 1)) * (y1 - y0);
      for (let px = 0; px < gw; px++) {
        const wx = x0 + (px / (gw - 1)) * (x1 - x0);
        const l = land.eval(wx, wy).loss;
        vals[py * gw + px] = l;
        if (l < minL) minL = l;
        if (l > maxL) maxL = l;
      }
    }
    const lspan = Math.max(1e-6, maxL - minL);
    for (let i = 0; i < gw * gh; i++) {
      const u = (vals[i] - minL) / lspan;
      const rgb = viridisColor(u);
      const idx = i * 4;
      img.data[idx] = rgb[0]; img.data[idx + 1] = rgb[1]; img.data[idx + 2] = rgb[2]; img.data[idx + 3] = 195;
    }
    octx.putImageData(img, 0, 0);
    ctx.drawImage(off, 0, 0, w, h);

    // Draw Lp ball
    drawLpBall(ctx, toPxX, toPxY, r.x, r.y, state.rho, state.normType, "rgba(255,255,255,0.14)", "#ffffff");

    // 1) Perturbation vector w_t -> w_adv
    drawArrow(ctx, toPxX(r.x), toPxY(r.y), toPxX(r.advX), toPxY(r.advY), "#fb923c", 3.0);
    // 2) SGD step from w_t
    drawArrow(ctx, toPxX(r.x), toPxY(r.y), toPxX(r.sgdStepX), toPxY(r.sgdStepY), "#ff4d4f", 2.6);
    // 3) SAM step from w_t (gradient evaluated at w_adv)
    drawArrow(ctx, toPxX(r.x), toPxY(r.y), toPxX(r.nextX), toPxY(r.nextY), "#22d3ee", 3.2);
    // Optional 2nd order arrow
    if (state.showSecondOrder) {
      drawArrow(ctx, toPxX(r.x), toPxY(r.y), toPxX(r.next2X), toPxY(r.next2Y), tc.second, 2.5);
    }

    // Also dashed parallel arrow at w_adv showing gradient direction transferred back to w_t
    ctx.save();
    ctx.setLineDash([4, 4]);
    drawArrow(
      ctx,
      toPxX(r.advX),
      toPxY(r.advY),
      toPxX(r.advX + (r.nextX - r.x)),
      toPxY(r.advY + (r.nextY - r.y)),
      "rgba(34,211,238,0.65)",
      1.8
    );
    ctx.restore();

    // Points & labels
    function dotLabel(wx, wy, color, label, dy = -10) {
      const px = toPxX(wx), py = toPxY(wy);
      ctx.fillStyle = color;
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      ctx.font = "bold 11px sans-serif";
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, px + 7, py + dy);
    }
    dotLabel(r.x, r.y, "#ffffff", "w_t", 14);
    dotLabel(r.advX, r.advY, "#fb923c", "w_adv", -6);
    dotLabel(r.sgdStepX, r.sgdStepY, "#ff4d4f", "SGD", 14);
    dotLabel(r.nextX, r.nextY, "#22d3ee", "SAM", -8);

    // Legend chip top-left
    ctx.fillStyle = "rgba(15,23,42,0.72)";
    ctx.fillRect(8, 8, 228, 42);
    ctx.fillStyle = "#fff";
    ctx.font = "11px sans-serif";
    ctx.fillText(`Bước t=${tEnd} | Chuẩn L_${state.normType} (ρ=${state.rho.toFixed(2)})`, 14, 24);
    ctx.fillText("Cam: +ε̂(w)  |  Đỏ: SGD  |  Lục: SAM", 14, 41);
  }

  function renderTab1Surface3D(canvas, sim, state) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    const land = sim.land;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    const [x0, x1] = land.xlim;
    const [y0, y1] = land.ylim;
    const nx = 24, ny = 24;
    const xs = [], ys = [], Z = [];
    let maxZ = 0;
    for (let i = 0; i < nx; i++) xs.push(x0 + (i / (nx - 1)) * (x1 - x0));
    for (let j = 0; j < ny; j++) ys.push(y0 + (j / (ny - 1)) * (y1 - y0));
    for (let i = 0; i < nx; i++) {
      const row = [];
      for (let j = 0; j < ny; j++) {
        const l = Math.min(3.2, land.eval(xs[i], ys[j]).loss);
        row.push(l);
        if (l > maxZ) maxZ = l;
      }
      Z.push(row);
    }
    const zScale = maxZ > 0 ? 1.5 / maxZ : 1.0;

    const az = state.camAz;
    const el = state.camEl;
    const ca = Math.cos(az), sa = Math.sin(az);
    const ce = Math.cos(el), se = Math.sin(el);
    const scale = Math.min(w, h) * 0.25;

    function project(wx, wy, wz) {
      const x = (wx - 0.1) * 0.85;
      const y = wy * 0.95;
      const z = wz * zScale - 0.6;
      const rx = ca * x - sa * y;
      const ry = sa * x + ca * y;
      const rz = z;
      const py = ce * ry - se * rz;
      const pz = se * ry + ce * rz;
      const persp = 4.2 / (4.2 - py);
      return {
        px: w * 0.5 + rx * scale * persp,
        py: h * 0.56 - pz * scale * persp,
        depth: py,
      };
    }

    // Build quads and painter's sort back-to-front
    const quads = [];
    for (let i = 0; i < nx - 1; i++) {
      for (let j = 0; j < ny - 1; j++) {
        const p00 = project(xs[i], ys[j], Z[i][j]);
        const p10 = project(xs[i + 1], ys[j], Z[i + 1][j]);
        const p11 = project(xs[i + 1], ys[j + 1], Z[i + 1][j + 1]);
        const p01 = project(xs[i], ys[j + 1], Z[i][j + 1]);
        const zAvg = 0.25 * (Z[i][j] + Z[i + 1][j] + Z[i + 1][j + 1] + Z[i][j + 1]);
        const dAvg = 0.25 * (p00.depth + p10.depth + p11.depth + p01.depth);
        quads.push({ pts: [p00, p10, p11, p01], zAvg, dAvg });
      }
    }
    quads.sort((a, b) => a.dAvg - b.dAvg);

    for (let k = 0; k < quads.length; k++) {
      const q = quads[k];
      const u = maxZ > 0 ? q.zAvg / maxZ : 0;
      const rgb = viridisColor(u);
      ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.82)`;
      ctx.strokeStyle = tc.isDark ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.12)";
      ctx.lineWidth = 0.6;
      ctx.beginPath();
      ctx.moveTo(q.pts[0].px, q.pts[0].py);
      ctx.lineTo(q.pts[1].px, q.pts[1].py);
      ctx.lineTo(q.pts[2].px, q.pts[2].py);
      ctx.lineTo(q.pts[3].px, q.pts[3].py);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // Draw 3D trajectories above surface
    const tEnd = Math.min(state.step, sim.sam.length - 1);
    function draw3dTraj(arr, color) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      for (let i = 0; i <= tEnd; i++) {
        const pt = arr[i];
        const p = project(pt.x, pt.y, Math.min(3.2, pt.loss) + 0.04);
        if (i === 0) ctx.moveTo(p.px, p.py);
        else ctx.lineTo(p.px, p.py);
      }
      ctx.stroke();
      const last = arr[tEnd];
      const pl = project(last.x, last.y, Math.min(3.2, last.loss) + 0.05);
      ctx.fillStyle = color;
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(pl.px, pl.py, 5.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      ctx.restore();
    }
    draw3dTraj(sim.sgd, "#ff4d4f");
    draw3dTraj(sim.sam, "#22d3ee");
  }

  function renderLineChart(canvas, seriesList, xLabel, yLabel, opts = {}) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 48, r: 16, t: 22, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    let maxLen = 1;
    let yMin = opts.yMin !== undefined ? opts.yMin : Infinity;
    let yMax = opts.yMax !== undefined ? opts.yMax : -Infinity;
    for (const s of seriesList) {
      if (s.data.length > maxLen) maxLen = s.data.length;
      for (const v of s.data) {
        if (opts.yMin === undefined && v < yMin) yMin = v;
        if (opts.yMax === undefined && v > yMax) yMax = v;
      }
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || yMax <= yMin) {
      yMin = 0; yMax = 1;
    }
    const yPad = (yMax - yMin) * 0.08;
    if (opts.yMin === undefined) yMin = Math.max(0, yMin - yPad);
    if (opts.yMax === undefined) yMax = yMax + yPad;

    // Grid
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = tc.muted;
    ctx.font = "11px sans-serif";
    for (let k = 0; k <= 4; k++) {
      const yy = pad.t + (k / 4) * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
      const val = yMax - (k / 4) * (yMax - yMin);
      ctx.fillText(val >= 10 ? val.toFixed(1) : val.toFixed(2), 4, yy + 4);
    }

    // Axes labels
    ctx.fillStyle = tc.muted;
    ctx.fillText(xLabel, w * 0.5 - 30, h - 6);
    ctx.fillText(yLabel, pad.l, 14);

    for (const s of seriesList) {
      if (s.data.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2.3;
      if (s.dash) ctx.setLineDash(s.dash);
      ctx.beginPath();
      for (let i = 0; i < s.data.length; i++) {
        const px = pad.l + (i / Math.max(1, maxLen - 1)) * pw;
        const py = pad.t + (1 - (s.data[i] - yMin) / (yMax - yMin)) * ph;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Legend top-right
    let lx = w - pad.r - 170;
    let ly = pad.t + 6;
    for (const s of seriesList) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, ly, 12, 3);
      ctx.fillStyle = tc.text;
      ctx.font = "11px sans-serif";
      ctx.fillText(s.label, lx + 17, ly + 4);
      ly += 16;
    }
  }

  // ===========================================================================
  // TAB 2 RENDERERS: DECISION BOUNDARY HEATMAPS
  // ===========================================================================
  function renderTab2Boundary(canvas, model, points, highlightNoisy) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    ctx.clearRect(0, 0, w, h);

    const x0 = -2.2, x1 = 2.2, y0 = -2.0, y1 = 2.0;
    const gw = 76, gh = 60;
    const off = document.createElement("canvas");
    off.width = gw; off.height = gh;
    const octx = off.getContext("2d");
    const img = octx.createImageData(gw, gh);

    for (let py = 0; py < gh; py++) {
      const wy = y1 - (py / (gh - 1)) * (y1 - y0);
      for (let px = 0; px < gw; px++) {
        const wx = x0 + (px / (gw - 1)) * (x1 - x0);
        const p = model.predictProb(wx, wy);
        // Smooth coral (class 0) to cyan-blue (class 1) decision field
        const idx = (py * gw + px) * 4;
        const r = Math.round(239 * (1 - p) + 14 * p);
        const g = Math.round(68 * (1 - p) + 165 * p);
        const b = Math.round(68 * (1 - p) + 233 * p);
        const contourBoost = Math.abs(p - 0.5) < 0.04 ? 255 : 0;
        img.data[idx] = contourBoost ? 255 : r;
        img.data[idx + 1] = contourBoost ? 255 : g;
        img.data[idx + 2] = contourBoost ? 255 : b;
        img.data[idx + 3] = contourBoost ? 230 : (tc.isDark ? 120 : 105);
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.drawImage(off, 0, 0, w, h);

    const toPxX = (wx) => ((wx - x0) / (x1 - x0)) * w;
    const toPxY = (wy) => ((y1 - wy) / (y1 - y0)) * h;

    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const px = toPxX(pt.x), py = toPxY(pt.y);
      ctx.fillStyle = pt.label === 0 ? "#dc2626" : "#0284c7";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(px, py, 4.3, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      if (highlightNoisy && pt.isNoisy) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.arc(px, py, 7.2, 0, 2 * Math.PI);
        ctx.stroke();
      }
    }
  }

  // ===========================================================================
  // TAB 3 RENDERERS: PAC-BAYES CLOUDS & U-SHAPED BOUND CURVE
  // ===========================================================================
  function renderTab3Clouds(canvas, clouds, rho) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    const land = SAMDemo.Math.LANDSCAPES.doublewell;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    const halfW = Math.floor(w / 2);
    const panels = [
      { title: "Cực tiểu NHỌN (Sharp)", data: clouds.sharp, ox: 0, pw: halfW - 4, color: tc.sgd },
      { title: "Cực tiểu PHẲNG (Flat)", data: clouds.flat, ox: halfW + 4, pw: w - halfW - 4, color: tc.sam },
    ];

    const span = Math.max(rho * 1.85, 0.85);
    for (const pan of panels) {
      const cx = pan.data.center[0], cy = pan.data.center[1];
      const x0 = cx - span, x1 = cx + span;
      const y0 = cy - span, y1 = cy + span;
      const topPad = 28;
      const ph = h - topPad - 8;

      // Local contour tile
      const gw = 70, gh = 60;
      const off = document.createElement("canvas");
      off.width = gw; off.height = gh;
      const octx = off.getContext("2d");
      const img = octx.createImageData(gw, gh);
      for (let py = 0; py < gh; py++) {
        const wy = y1 - (py / (gh - 1)) * (y1 - y0);
        for (let px = 0; px < gw; px++) {
          const wx = x0 + (px / (gw - 1)) * (x1 - x0);
          const l = land.eval(wx, wy).loss;
          const u = Math.min(1, Math.max(0, (l - 0.5) / 2.0));
          const rgb = viridisColor(u);
          const idx = (py * gw + px) * 4;
          img.data[idx] = rgb[0]; img.data[idx + 1] = rgb[1]; img.data[idx + 2] = rgb[2]; img.data[idx + 3] = 200;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.drawImage(off, pan.ox, topPad, pan.pw, ph);

      const toPxX = (wx) => pan.ox + ((wx - x0) / (x1 - x0)) * pan.pw;
      const toPxY = (wy) => topPad + ((y1 - wy) / (y1 - y0)) * ph;

      // Radius rho ball
      drawLpBall(ctx, toPxX, toPxY, cx, cy, rho, "2", "rgba(255,255,255,0.12)", "#ffffff");

      // Gaussian samples
      for (const pt of pan.data.pts) {
        const px = toPxX(cx + pt.dx), py = toPxY(cy + pt.dy);
        if (px < pan.ox || px > pan.ox + pan.pw || py < topPad || py > topPad + ph) continue;
        ctx.fillStyle = pt.inside ? "#fde047" : "#fb7185";
        ctx.beginPath(); ctx.arc(px, py, 2.7, 0, 2 * Math.PI); ctx.fill();
      }
      // Center
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(toPxX(cx), toPxY(cy), 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();

      ctx.fillStyle = pan.color;
      ctx.font = "bold 12px sans-serif";
      ctx.fillText(`${pan.title} | Trong cầu ρ: ${(pan.data.insideFrac * 100).toFixed(0)}%`, pan.ox + 6, 18);
    }
  }

  function renderTab3BoundChart(canvas, params) {
    const { ctx, w, h } = prepCanvas(canvas);
    const tc = getThemeColors();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 48, r: 18, t: 24, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const M = 100;
    const logMin = Math.log10(0.02), logMax = Math.log10(0.85);
    const rhos = [], sharpB = [], flatB = [], compB = [];
    for (let i = 0; i < M; i++) {
      const r = Math.pow(10, logMin + (i / (M - 1)) * (logMax - logMin));
      const c = SAMDemo.Math.pacBayesComplexity(params.wNorm, r, params.k, params.n);
      const empS = 0.01 + 0.5 * 80.0 * r * r;
      const empF = 0.02 + 0.5 * 8.0 * r * r;
      rhos.push(r);
      compB.push(c);
      sharpB.push(empS + c);
      flatB.push(empF + c);
    }

    let optIdx = 0;
    for (let i = 1; i < M; i++) if (flatB[i] < flatB[optIdx]) optIdx = i;

    const yMin = 0, yMax = 2.0;
    const toX = (r) => pad.l + ((Math.log10(r) - logMin) / (logMax - logMin)) * pw;
    const toY = (v) => pad.t + (1 - Math.min(yMax, Math.max(yMin, v)) / yMax) * ph;

    // Grid
    ctx.strokeStyle = tc.grid;
    ctx.fillStyle = tc.muted;
    ctx.font = "11px sans-serif";
    for (let k = 0; k <= 4; k++) {
      const val = (k / 4) * yMax;
      const yy = toY(val);
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
      ctx.fillText(val.toFixed(1), 8, yy + 4);
    }
    for (const rt of [0.03, 0.05, 0.1, 0.2, 0.4, 0.8]) {
      const xx = toX(rt);
      ctx.beginPath(); ctx.moveTo(xx, pad.t); ctx.lineTo(xx, h - pad.b); ctx.stroke();
      ctx.fillText(String(rt), xx - 10, h - 12);
    }
    ctx.fillText("Bán kính ρ (thang log)", w * 0.5 - 45, h - 2);

    function drawCurve(arr, col, dash = null, width = 2.4) {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < M; i++) {
        const px = toX(rhos[i]), py = toY(arr[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    drawCurve(compB, tc.success, [5, 4], 2.0);
    drawCurve(sharpB, tc.sgd, null, 2.4);
    drawCurve(flatB, tc.sam, null, 2.8);

    // Current rho vertical marker
    const curX = toX(params.rho);
    ctx.save();
    ctx.strokeStyle = tc.accent;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(curX, pad.t); ctx.lineTo(curX, h - pad.b); ctx.stroke();
    ctx.restore();

    // Optimal rho* marker
    const optX = toX(rhos[optIdx]), optY = toY(flatB[optIdx]);
    ctx.fillStyle = "#ef4444";
    ctx.beginPath(); ctx.arc(optX, optY, 5.5, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = tc.text;
    ctx.font = "bold 11px sans-serif";
    ctx.fillText(`ρ* ≈ ${rhos[optIdx].toFixed(3)}`, optX + 8, optY - 6);

    // Legend
    ctx.fillStyle = tc.sgd; ctx.fillRect(w - 195, 28, 12, 3);
    ctx.fillStyle = tc.text; ctx.fillText("Bound: Cực tiểu Nhọn", w - 178, 32);
    ctx.fillStyle = tc.sam; ctx.fillRect(w - 195, 45, 12, 3);
    ctx.fillStyle = tc.text; ctx.fillText("Bound: Cực tiểu Phẳng", w - 178, 49);
    ctx.fillStyle = tc.success; ctx.fillRect(w - 195, 62, 12, 3);
    ctx.fillStyle = tc.text; ctx.fillText("Độ phức tạp h(||w||²/ρ²)", w - 178, 66);

    return { optRho: rhos[optIdx], optBound: flatB[optIdx] };
  }

  SAMDemo.Render = {
    getThemeColors,
    renderTab1Contour,
    renderTab1Zoom,
    renderTab1Surface3D,
    renderLineChart,
    renderTab2Boundary,
    renderTab3Clouds,
    renderTab3BoundChart,
  };
})(window);
