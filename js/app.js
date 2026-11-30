(function (global) {
  "use strict";

  const SAMDemo = (global.SAMDemo = global.SAMDemo || {});
  const M = SAMDemo.Math;
  const R = SAMDemo.Render;

  // ===========================================================================
  // THEME & TAB MANAGEMENT
  // ===========================================================================
  let activeTab = "tab1";

  function initTheme() {
    const saved = localStorage.getItem("sam_theme") || "light";
    setTheme(saved);
    document.getElementById("themeToggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      setTheme(cur === "dark" ? "light" : "dark");
    });
  }

  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("sam_theme", theme);
    document.getElementById("themeIcon").innerHTML = theme === "dark" ? "&#9728;" : "&#9790;";
    document.getElementById("themeLabel").textContent = theme === "dark" ? "Chế độ Sáng" : "Chế độ Tối";
    redrawActiveTab();
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        if (target === activeTab) return;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === target);
        });
        activeTab = target;
        requestAnimationFrame(redrawActiveTab);
      });
    });
  }

  // ===========================================================================
  // TAB 1 STATE & CONTROLLERS
  // ===========================================================================
  const t1 = {
    landscape: "manifold",
    normType: "2",
    rho: 0.45,
    lr: 0.10,
    pgaK: 1,
    showSecondOrder: false,
    w0: null,
    step: 0,
    playing: false,
    rafId: null,
    lastTick: 0,
    camAz: -0.75,
    camEl: 0.55,
    sim: null,
  };

  function recomputeT1(resetStepToZero = false) {
    t1.sim = M.simulate2DTrajectories({
      landscape: t1.landscape,
      w0: t1.w0,
      rho: t1.rho,
      lr: t1.lr,
      normType: t1.normType,
      pgaK: t1.pgaK,
    });
    const maxSteps = t1.sim.sam.length - 1;
    const stepSlider = document.getElementById("t1StepSlider");
    stepSlider.max = String(maxSteps);
    if (resetStepToZero) t1.step = 0;
    else t1.step = Math.min(t1.step, maxSteps);
    stepSlider.value = String(t1.step);
    updateT1Formulas();
    drawTab1();
  }

  function updateT1Formulas() {
    const dualEl = document.getElementById("t1DualFormula");
    const updEl = document.getElementById("t1UpdateFormula");
    if (t1.normType === "2") dualEl.innerHTML = "&epsilon;&#770;(w) = &rho; &middot; &nabla;L(w) / ‖&nabla;L(w)‖<sub>2</sub>";
    else if (t1.normType === "inf") dualEl.innerHTML = "&epsilon;&#770;(w) = &rho; &middot; sign(&nabla;L(w))";
    else if (t1.normType === "1") dualEl.innerHTML = "&epsilon;&#770;(w) = &rho; &middot; e<sub>i*</sub> &middot; sign(g<sub>i*</sub>), i* = argmax |g<sub>i</sub>|";
    else dualEl.innerHTML = "&epsilon;&#770;(w) = &rho; &middot; z / ‖z‖<sub>2</sub>, z ~ N(0, I)";

    updEl.innerHTML = t1.showSecondOrder
      ? "w<sub>t+1</sub> = w<sub>t</sub> &minus; &eta; [g<sub>1st</sub> + (d&epsilon;&#770;/dw)<sup>T</sup> g<sub>1st</sub>]"
      : "w<sub>t+1</sub> = w<sub>t</sub> &minus; &eta; &nabla;L(w<sub>t</sub> + &epsilon;&#770;(w<sub>t</sub>))";

    document.getElementById("t1Legend2nd").style.display = t1.showSecondOrder ? "inline-block" : "none";
    document.getElementById("t1Legend2ndTxt").style.display = t1.showSecondOrder ? "inline" : "none";
  }

  function drawTab1() {
    if (!t1.sim) return;
    const s = Math.min(t1.step, t1.sim.sam.length - 1);
    const maxS = t1.sim.sam.length - 1;
    document.getElementById("t1StepVal").textContent = `${s} / ${maxS}`;

    const rSgd = t1.sim.sgd[s];
    const rSam = t1.sim.sam[s];
    document.getElementById("t1SgdLoss").textContent = `L = ${rSgd.loss.toFixed(4)}`;
    document.getElementById("t1SgdLam").innerHTML = `&lambda;<sub>max</sub> = ${rSgd.lamMax.toFixed(2)} &bull; Sharp = ${rSgd.sharpness.toFixed(3)}`;
    document.getElementById("t1SamLoss").textContent = `L = ${rSam.loss.toFixed(4)}`;
    document.getElementById("t1SamLam").innerHTML = `&lambda;<sub>max</sub> = ${rSam.lamMax.toFixed(2)} &bull; Sharp = ${rSam.sharpness.toFixed(3)}`;
    document.getElementById("t1CosSim").innerHTML = `cos(g<sub>1</sub>, g<sub>full</sub>) = ${rSam.cos12.toFixed(3)}`;
    const ratio = rSgd.lamMax / Math.max(0.05, rSam.lamMax);
    document.getElementById("t1SharpRatio").textContent = `Tỉ lệ độ cong SGD/SAM: ${ratio.toFixed(1)}×`;

    R.renderTab1Contour(document.getElementById("t1ContourCanvas"), t1.sim, t1);
    R.renderTab1Zoom(document.getElementById("t1ZoomCanvas"), t1.sim, t1);
    R.renderTab1Surface3D(document.getElementById("t1Surface3DCanvas"), t1.sim, t1);

    const tc = R.getThemeColors();
    R.renderLineChart(
      document.getElementById("t1CurveCanvas"),
      [
        { label: "SGD λ_max", data: t1.sim.sgd.slice(0, s + 1).map((d) => d.lamMax), color: tc.sgd },
        { label: "SAM λ_max", data: t1.sim.sam.slice(0, s + 1).map((d) => d.lamMax), color: tc.sam },
        { label: "SAM Sharpness", data: t1.sim.sam.slice(0, s + 1).map((d) => d.sharpness), color: tc.second, dash: [4, 4] },
      ],
      "Bước lặp t",
      "Độ nhọn / λ_max"
    );
  }

  function startT1Play() {
    if (t1.playing) {
      t1.playing = false;
      document.getElementById("t1PlayBtn").innerHTML = "&#9654; Chạy / Tạm dừng";
      return;
    }
    if (t1.step >= t1.sim.sam.length - 1) t1.step = 0;
    t1.playing = true;
    document.getElementById("t1PlayBtn").innerHTML = "&#10074;&#10074; Tạm dừng";
    t1.lastTick = performance.now();

    function loop(now) {
      if (!t1.playing) return;
      if (now - t1.lastTick >= 35) {
        t1.lastTick = now;
        const maxS = t1.sim.sam.length - 1;
        if (t1.step < maxS) {
          t1.step += 1;
          document.getElementById("t1StepSlider").value = String(t1.step);
          drawTab1();
        } else {
          t1.playing = false;
          document.getElementById("t1PlayBtn").innerHTML = "&#9654; Chạy / Tạm dừng";
          return;
        }
      }
      t1.rafId = requestAnimationFrame(loop);
    }
    t1.rafId = requestAnimationFrame(loop);
  }

  function applyT1Preset(id) {
    t1.playing = false;
    document.getElementById("t1PlayBtn").innerHTML = "&#9654; Chạy / Tạm dừng";
    document.querySelectorAll("#tab1 .preset-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-preset") === id);
    });

    if (id === "t1_manifold") {
      t1.landscape = "manifold"; t1.normType = "2"; t1.rho = 0.45; t1.lr = 0.10; t1.pgaK = 1; t1.showSecondOrder = false; t1.w0 = null;
      syncT1Inputs();
      recomputeT1(true);
      t1.step = t1.sim.sam.length - 1;
      document.getElementById("t1StepSlider").value = String(t1.step);
      drawTab1();
    } else if (id === "t1_fig2") {
      t1.landscape = "manifold"; t1.normType = "2"; t1.rho = 0.50; t1.lr = 0.12; t1.pgaK = 1; t1.showSecondOrder = false; t1.w0 = [-1.15, 0.55];
      syncT1Inputs();
      recomputeT1(true);
      t1.step = 2;
      document.getElementById("t1StepSlider").value = "2";
      drawTab1();
    } else if (id === "t1_dualnorm") {
      t1.landscape = "rotated"; t1.normType = "inf"; t1.rho = 0.45; t1.lr = 0.10; t1.pgaK = 1; t1.showSecondOrder = false; t1.w0 = null;
      syncT1Inputs();
      recomputeT1(true);
      t1.step = 6;
      document.getElementById("t1StepSlider").value = "6";
      drawTab1();
    } else if (id === "t1_secondorder") {
      t1.landscape = "manifold"; t1.normType = "2"; t1.rho = 0.45; t1.lr = 0.10; t1.pgaK = 1; t1.showSecondOrder = true; t1.w0 = null;
      syncT1Inputs();
      recomputeT1(true);
      t1.step = 40;
      document.getElementById("t1StepSlider").value = "40";
      drawTab1();
    }
  }

  function syncT1Inputs() {
    document.getElementById("t1Landscape").value = t1.landscape;
    document.getElementById("t1Norm").value = t1.normType;
    document.getElementById("t1NormVal").textContent = t1.normType === "inf" ? "p = ∞" : t1.normType === "random" ? "Random" : `p = ${t1.normType}`;
    document.getElementById("t1Rho").value = String(t1.rho);
    document.getElementById("t1RhoVal").textContent = t1.rho.toFixed(2);
    document.getElementById("t1Lr").value = String(t1.lr);
    document.getElementById("t1LrVal").textContent = t1.lr.toFixed(2);
    document.getElementById("t1Pga").value = String(t1.pgaK);
    document.getElementById("t1PgaVal").textContent = t1.pgaK === 1 ? "1 (Taylor)" : `${t1.pgaK} bước PGA`;
    document.getElementById("t1ShowSecondOrder").checked = t1.showSecondOrder;
  }

  function initTab1() {
    document.getElementById("t1Landscape").addEventListener("change", (e) => {
      t1.landscape = e.target.value; t1.w0 = null; recomputeT1(true);
    });
    document.getElementById("t1Norm").addEventListener("change", (e) => {
      t1.normType = e.target.value; syncT1Inputs(); recomputeT1(false);
    });
    document.getElementById("t1Rho").addEventListener("input", (e) => {
      t1.rho = parseFloat(e.target.value); syncT1Inputs(); recomputeT1(false);
    });
    document.getElementById("t1Lr").addEventListener("input", (e) => {
      t1.lr = parseFloat(e.target.value); syncT1Inputs(); recomputeT1(false);
    });
    document.getElementById("t1Pga").addEventListener("input", (e) => {
      t1.pgaK = parseInt(e.target.value, 10); syncT1Inputs(); recomputeT1(false);
    });
    document.getElementById("t1ShowSecondOrder").addEventListener("change", (e) => {
      t1.showSecondOrder = e.target.checked; updateT1Formulas(); drawTab1();
    });
    document.getElementById("t1StepSlider").addEventListener("input", (e) => {
      t1.playing = false;
      document.getElementById("t1PlayBtn").innerHTML = "&#9654; Chạy / Tạm dừng";
      t1.step = parseInt(e.target.value, 10);
      drawTab1();
    });
    document.getElementById("t1PlayBtn").addEventListener("click", startT1Play);
    document.getElementById("t1StepBtn").addEventListener("click", () => {
      t1.playing = false;
      t1.step = Math.min(t1.step + 1, t1.sim.sam.length - 1);
      document.getElementById("t1StepSlider").value = String(t1.step);
      drawTab1();
    });
    document.getElementById("t1ResetBtn").addEventListener("click", () => {
      t1.playing = false; t1.step = 0;
      document.getElementById("t1PlayBtn").innerHTML = "&#9654; Chạy / Tạm dừng";
      document.getElementById("t1StepSlider").value = "0";
      drawTab1();
    });

    // Click contour canvas to drop w0
    const contourEl = document.getElementById("t1ContourCanvas");
    contourEl.addEventListener("mousedown", (e) => {
      const rect = contourEl.getBoundingClientRect();
      const [x0, x1] = t1.sim.land.xlim;
      const [y0, y1] = t1.sim.land.ylim;
      const wx = x0 + ((e.clientX - rect.left) / rect.width) * (x1 - x0);
      const wy = y1 - ((e.clientY - rect.top) / rect.height) * (y1 - y0);
      t1.w0 = [wx, wy];
      recomputeT1(false);
      if (t1.step === 0) { t1.step = t1.sim.sam.length - 1; document.getElementById("t1StepSlider").value = String(t1.step); }
      drawTab1();
    });

    // Drag 3D canvas to orbit
    const surfEl = document.getElementById("t1Surface3DCanvas");
    let dragging3D = false, lastX = 0, lastY = 0;
    surfEl.addEventListener("mousedown", (e) => { dragging3D = true; lastX = e.clientX; lastY = e.clientY; });
    window.addEventListener("mouseup", () => { dragging3D = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging3D) return;
      t1.camAz += (e.clientX - lastX) * 0.01;
      t1.camEl = Math.max(0.15, Math.min(1.4, t1.camEl + (e.clientY - lastY) * 0.01));
      lastX = e.clientX; lastY = e.clientY;
      drawTab1();
    });

    document.querySelectorAll("#tab1 .preset-btn").forEach((b) => {
      b.addEventListener("click", () => applyT1Preset(b.getAttribute("data-preset")));
    });
    applyT1Preset("t1_manifold");
  }

  // ===========================================================================
  // TAB 2 STATE & REAL-TIME NEURAL NET TRAINING
  // ===========================================================================
  const t2 = {
    dataset: "moons",
    noisePct: 0,
    rho: 0.25,
    lr: 0.55,
    mSize: 0,
    highlightNoisy: true,
    data: null,
    sgdModel: null,
    samModel: null,
    epoch: 0,
    maxEpochs: 800,
    training: false,
    hist: { sgdAcc: [], samAcc: [], sgdLam: [], samLam: [] },
    lastSgdLam: 0,
    lastSamLam: 0,
  };

  function resetTab2(autoTrain = false) {
    t2.training = false;
    document.getElementById("t2TrainBtn").innerHTML = "&#9654; Train / Tạm dừng";
    t2.data = M.generateDataset2D(t2.dataset, 180, 280, t2.noisePct, 42);
    t2.sgdModel = new M.MLP2D(7);
    t2.samModel = t2.sgdModel.clone();
    t2.epoch = 0;
    t2.hist = { sgdAcc: [], samAcc: [], sgdLam: [], samLam: [] };
    recordTab2Metrics();
    drawTab2();
    if (autoTrain) startTab2Train();
  }

  function recordTab2Metrics() {
    const sgdTest = t2.sgdModel.evaluateAccuracy(t2.data.test, true) * 100;
    const samTest = t2.samModel.evaluateAccuracy(t2.data.test, true) * 100;
    const sgdTr = t2.sgdModel.evaluateAccuracy(t2.data.train, false) * 100;
    const samTr = t2.samModel.evaluateAccuracy(t2.data.train, false) * 100;
    t2.lastSgdLam = t2.sgdModel.estimateTopHessianEigenvalue(t2.data.train, 10);
    t2.lastSamLam = t2.samModel.estimateTopHessianEigenvalue(t2.data.train, 10);

    t2.hist.sgdAcc.push(sgdTest);
    t2.hist.samAcc.push(samTest);
    t2.hist.sgdLam.push(t2.lastSgdLam);
    t2.hist.samLam.push(t2.lastSamLam);

    document.getElementById("t2EpochA").textContent = String(t2.epoch);
    document.getElementById("t2EpochB").textContent = String(t2.epoch);
    document.getElementById("t2SgdTest").textContent = `Test Sạch: ${sgdTest.toFixed(1)}%`;
    document.getElementById("t2SgdSub").innerHTML = `Train: ${sgdTr.toFixed(1)}% &bull; &lambda;<sub>max</sub>: ${t2.lastSgdLam.toFixed(2)}`;
    document.getElementById("t2SamTest").textContent = `Test Sạch: ${samTest.toFixed(1)}%`;
    document.getElementById("t2SamSub").innerHTML = `Train: ${samTr.toFixed(1)}% &bull; &lambda;<sub>max</sub>: ${t2.lastSamLam.toFixed(2)}`;
    const diff = samTest - sgdTest;
    document.getElementById("t2AccGap").textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}% Test Acc`;
    const hRatio = t2.lastSgdLam / Math.max(0.05, t2.lastSamLam);
    document.getElementById("t2HessGap").innerHTML = `Độ nhọn &lambda;<sub>max</sub> SGD / SAM: ${hRatio.toFixed(1)}&times;`;
  }

  function drawTab2() {
    if (!t2.sgdModel || !t2.data) return;
    R.renderTab2Boundary(document.getElementById("t2SgdCanvas"), t2.sgdModel, t2.data.train, t2.highlightNoisy);
    R.renderTab2Boundary(document.getElementById("t2SamCanvas"), t2.samModel, t2.data.train, t2.highlightNoisy);

    const tc = R.getThemeColors();
    R.renderLineChart(
      document.getElementById("t2AccChart"),
      [
        { label: "SGD Test Sạch (%)", data: t2.hist.sgdAcc, color: tc.sgd },
        { label: "SAM Test Sạch (%)", data: t2.hist.samAcc, color: tc.sam },
      ],
      "Lần đo (mỗi 20 bước)",
      "Accuracy (%)",
      { yMin: 40, yMax: 100 }
    );
    R.renderLineChart(
      document.getElementById("t2HessChart"),
      [
        { label: "SGD λ_max", data: t2.hist.sgdLam, color: tc.sgd },
        { label: "SAM λ_max", data: t2.hist.samLam, color: tc.sam },
      ],
      "Lần đo (mỗi 20 bước)",
      "Hessian λ_max"
    );
  }

  function startTab2Train() {
    if (t2.training) {
      t2.training = false;
      document.getElementById("t2TrainBtn").innerHTML = "&#9654; Train / Tạm dừng";
      return;
    }
    if (t2.epoch >= t2.maxEpochs) resetTab2(false);
    t2.training = true;
    document.getElementById("t2TrainBtn").innerHTML = "&#10074;&#10074; Tạm dừng";

    function tick() {
      if (!t2.training) return;
      const stepsPerFrame = 20;
      for (let i = 0; i < stepsPerFrame && t2.epoch < t2.maxEpochs; i++) {
        t2.sgdModel.stepSGD(t2.data.train, t2.lr);
        t2.samModel.stepSAM(t2.data.train, t2.lr, t2.rho, t2.mSize);
        t2.epoch++;
      }
      recordTab2Metrics();
      if (activeTab === "tab2") drawTab2();
      if (t2.epoch < t2.maxEpochs) {
        requestAnimationFrame(tick);
      } else {
        t2.training = false;
        document.getElementById("t2TrainBtn").innerHTML = "&#9654; Train / Tạm dừng";
      }
    }
    requestAnimationFrame(tick);
  }

  function applyT2Preset(id) {
    document.querySelectorAll("#tab2 .preset-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-preset") === id);
    });
    if (id === "t2_clean") {
      t2.dataset = "moons"; t2.noisePct = 0; t2.rho = 0.25; t2.lr = 0.55; t2.mSize = 0; t2.maxEpochs = 450;
    } else if (id === "t2_noise35") {
      t2.dataset = "moons"; t2.noisePct = 35; t2.rho = 0.25; t2.lr = 0.60; t2.mSize = 0; t2.maxEpochs = 800;
    } else if (id === "t2_msharp") {
      t2.dataset = "moons"; t2.noisePct = 35; t2.rho = 0.22; t2.lr = 0.55; t2.mSize = 8; t2.maxEpochs = 700;
    }
    syncT2Inputs();
    resetTab2(true);
  }

  function syncT2Inputs() {
    document.getElementById("t2Dataset").value = t2.dataset;
    document.getElementById("t2Noise").value = String(t2.noisePct);
    document.getElementById("t2NoiseVal").textContent = `${t2.noisePct}%`;
    document.getElementById("t2Rho").value = String(t2.rho);
    document.getElementById("t2RhoVal").textContent = t2.rho.toFixed(2);
    document.getElementById("t2Lr").value = String(t2.lr);
    document.getElementById("t2LrVal").textContent = t2.lr.toFixed(2);
    document.getElementById("t2MSize").value = String(t2.mSize);
  }

  function initTab2() {
    document.getElementById("t2Dataset").addEventListener("change", (e) => {
      t2.dataset = e.target.value; resetTab2(false);
    });
    document.getElementById("t2Noise").addEventListener("input", (e) => {
      t2.noisePct = parseInt(e.target.value, 10); syncT2Inputs(); resetTab2(false);
    });
    document.getElementById("t2Rho").addEventListener("input", (e) => {
      t2.rho = parseFloat(e.target.value); syncT2Inputs();
    });
    document.getElementById("t2Lr").addEventListener("input", (e) => {
      t2.lr = parseFloat(e.target.value); syncT2Inputs();
    });
    document.getElementById("t2MSize").addEventListener("change", (e) => {
      t2.mSize = parseInt(e.target.value, 10); resetTab2(false);
    });
    document.getElementById("t2HighlightNoisy").addEventListener("change", (e) => {
      t2.highlightNoisy = e.target.checked; drawTab2();
    });
    document.getElementById("t2TrainBtn").addEventListener("click", startTab2Train);
    document.getElementById("t2ResetBtn").addEventListener("click", () => resetTab2(false));
    document.querySelectorAll("#tab2 .preset-btn").forEach((b) => {
      b.addEventListener("click", () => applyT2Preset(b.getAttribute("data-preset")));
    });
    syncT2Inputs();
    resetTab2(false);
  }

  // ===========================================================================
  // TAB 3 STATE & CONTROLLERS
  // ===========================================================================
  const t3 = {
    rho: 0.35,
    wNorm: 3.0,
    n: 50000,
    k: 1500,
    seed: 42,
  };

  function drawTab3() {
    const clouds = M.samplePacBayesClouds(t3.rho, t3.seed);
    const comp = M.pacBayesComplexity(t3.wNorm, t3.rho, t3.k, t3.n);
    const sharpBound = clouds.sharp.worstLoss + comp;
    const flatBound = clouds.flat.worstLoss + comp;

    document.getElementById("t3SharpStats").textContent = `E[L] = ${clouds.sharp.expectedLoss.toFixed(3)} | Worst = ${clouds.sharp.worstLoss.toFixed(3)}`;
    document.getElementById("t3SharpBound").textContent = `Chặn trên PAC-Bayes: ${sharpBound.toFixed(3)}`;
    document.getElementById("t3FlatStats").textContent = `E[L] = ${clouds.flat.expectedLoss.toFixed(3)} | Worst = ${clouds.flat.worstLoss.toFixed(3)}`;
    document.getElementById("t3FlatBound").textContent = `Chặn trên PAC-Bayes: ${flatBound.toFixed(3)}`;
    document.getElementById("t3CompVal").textContent = `h = ${comp.toFixed(3)}`;

    R.renderTab3Clouds(document.getElementById("t3CloudCanvas"), clouds, t3.rho);
    const bInfo = R.renderTab3BoundChart(document.getElementById("t3BoundCanvas"), t3);
    document.getElementById("t3RhoOpt").innerHTML = `Điểm tối ưu lý thuyết &rho;* &approx; ${bInfo.optRho.toFixed(3)} (Bound = ${bInfo.optBound.toFixed(3)})`;
  }

  function applyT3Preset(id) {
    document.querySelectorAll("#tab3 .preset-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-preset") === id);
    });
    if (id === "t3_ucurve") {
      t3.rho = 0.35; t3.wNorm = 3.0; t3.n = 50000; t3.k = 1500;
    } else {
      t3.rho = 0.25; t3.wNorm = 11.0; t3.n = 50000; t3.k = 1500;
    }
    syncT3Inputs();
    drawTab3();
  }

  function syncT3Inputs() {
    document.getElementById("t3Rho").value = String(t3.rho);
    document.getElementById("t3RhoVal").textContent = t3.rho.toFixed(2);
    document.getElementById("t3WNorm").value = String(t3.wNorm);
    document.getElementById("t3WNormVal").textContent = t3.wNorm.toFixed(1);
    document.getElementById("t3N").value = String(t3.n / 1000);
    document.getElementById("t3NVal").textContent = `${Math.round(t3.n / 1000)}k`;
    document.getElementById("t3K").value = String(t3.k);
    document.getElementById("t3KVal").textContent = String(t3.k);
  }

  function initTab3() {
    document.getElementById("t3Rho").addEventListener("input", (e) => {
      t3.rho = parseFloat(e.target.value); syncT3Inputs(); drawTab3();
    });
    document.getElementById("t3WNorm").addEventListener("input", (e) => {
      t3.wNorm = parseFloat(e.target.value); syncT3Inputs(); drawTab3();
    });
    document.getElementById("t3N").addEventListener("input", (e) => {
      t3.n = parseInt(e.target.value, 10) * 1000; syncT3Inputs(); drawTab3();
    });
    document.getElementById("t3K").addEventListener("input", (e) => {
      t3.k = parseInt(e.target.value, 10); syncT3Inputs(); drawTab3();
    });
    document.getElementById("t3ResampleBtn").addEventListener("click", () => {
      t3.seed += 1; drawTab3();
    });
    document.querySelectorAll("#tab3 .preset-btn").forEach((b) => {
      b.addEventListener("click", () => applyT3Preset(b.getAttribute("data-preset")));
    });
    syncT3Inputs();
    drawTab3();
  }

  function redrawActiveTab() {
    if (activeTab === "tab1") drawTab1();
    else if (activeTab === "tab2") drawTab2();
    else if (activeTab === "tab3") drawTab3();
  }

  window.addEventListener("resize", () => requestAnimationFrame(redrawActiveTab));

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initTabs();
    initTab1();
    initTab2();
    initTab3();
    if (typeof global.renderMathInElement === "function") {
      try {
        global.renderMathInElement(document.body, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false },
          ],
        });
      } catch (_) {}
    }
  });
})(window);
