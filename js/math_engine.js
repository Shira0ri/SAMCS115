(function (global) {
  "use strict";

  const SAMDemo = (global.SAMDemo = global.SAMDemo || {});

  // Deterministic PRNG (Mulberry32)
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  // ===========================================================================
  // TAB 1: 2D ANALYTIC LANDSCAPES, DUAL NORM, HVP 2ND-ORDER & PGA
  // ===========================================================================
  function baseManifold(x, y) {
    const z = Math.max(-40, Math.min(40, 2.2 * x));
    const sig = 1.0 / (1.0 + Math.exp(z));
    const c = 0.15 + 3.6 * sig;
    const dc = -3.6 * 2.2 * sig * (1.0 - sig);
    const over = x > 1.8 ? x - 1.8 : 0.0;
    const loss = c * y * y + 0.002 * over * over;
    const gx = dc * y * y + (x > 1.8 ? 0.004 * over : 0.0);
    const gy = 2.0 * c * y;
    return { loss, grad: [gx, gy] };
  }

  const ROT_ANG = (35 * Math.PI) / 180;
  const COS_R = Math.cos(ROT_ANG);
  const SIN_R = Math.sin(ROT_ANG);

  const LANDSCAPES = {
    manifold: {
      name: "Đa tạp Loss=0: Nhọn -> Phẳng",
      xlim: [-2.0, 2.2],
      ylim: [-1.2, 1.2],
      defaultW0: [-1.2, 0.55],
      steps: 140,
      eval(x, y) {
        return baseManifold(x, y);
      },
    },
    rotated: {
      name: "Đa tạp xoay 35°",
      xlim: [-2.0, 2.2],
      ylim: [-1.5, 1.5],
      defaultW0: [-1.3, -0.25],
      steps: 140,
      eval(x, y) {
        const u = COS_R * x + SIN_R * y;
        const v = -SIN_R * x + COS_R * y;
        const res = baseManifold(u, v);
        const gx = COS_R * res.grad[0] - SIN_R * res.grad[1];
        const gy = SIN_R * res.grad[0] + COS_R * res.grad[1];
        return { loss: res.loss, grad: [gx, gy] };
      },
    },
    doublewell: {
      name: "Double-Well (Hố nhọn vs Rộng)",
      xlim: [-2.1, 2.2],
      ylim: [-1.4, 1.4],
      defaultW0: [-0.82, 0.12],
      steps: 160,
      eval(x, y) {
        const d1 = (x + 1.1) ** 2 + (y + 0.15) ** 2;
        const d2 = (x - 1.1) ** 2 + (y - 0.15) ** 2;
        const e1 = 1.95 * Math.exp(-d1 / 0.14);
        const e2 = 1.90 * Math.exp(-d2 / 1.85);
        const loss = 2.6 - e1 - e2 + 0.04 * (x * x + y * y);
        const gx = e1 * (2 * (x + 1.1) / 0.14) + e2 * (2 * (x - 1.1) / 1.85) + 0.08 * x;
        const gy = e1 * (2 * (y + 0.15) / 0.14) + e2 * (2 * (y - 0.15) / 1.85) + 0.08 * y;
        return { loss, grad: [gx, gy] };
      },
    },
  };

  function exactHessian2D(land, x, y) {
    const h = 1e-4;
    const gxp = land.eval(x + h, y).grad;
    const gxm = land.eval(x - h, y).grad;
    const gyp = land.eval(x, y + h).grad;
    const gym = land.eval(x, y - h).grad;
    const Hxx = (gxp[0] - gxm[0]) / (2 * h);
    const Hxy = 0.5 * ((gxp[1] - gxm[1]) / (2 * h) + (gyp[0] - gym[0]) / (2 * h));
    const Hyy = (gyp[1] - gym[1]) / (2 * h);
    const tr = Hxx + Hyy;
    const disc = Math.sqrt(Math.max(0, (Hxx - Hyy) ** 2 + 4 * Hxy * Hxy));
    return {
      H: [
        [Hxx, Hxy],
        [Hxy, Hyy],
      ],
      lamMax: 0.5 * (tr + disc),
      lamMin: 0.5 * (tr - disc),
    };
  }

  function computeDualPerturbation(grad, rho, normType, rng) {
    const gx = grad[0];
    const gy = grad[1];
    const norm2 = Math.hypot(gx, gy);
    if (norm2 < 1e-12) return [0, 0];
    if (normType === "2" || normType === 2) {
      return [(rho * gx) / norm2, (rho * gy) / norm2];
    }
    if (normType === "inf" || normType === Infinity) {
      return [rho * Math.sign(gx), rho * Math.sign(gy)];
    }
    if (normType === "1" || normType === 1) {
      return Math.abs(gx) >= Math.abs(gy)
        ? [rho * Math.sign(gx), 0]
        : [0, rho * Math.sign(gy)];
    }
    if (normType === "random") {
      const ang = (rng ? rng() : Math.random()) * 2 * Math.PI;
      return [rho * Math.cos(ang), rho * Math.sin(ang)];
    }
    return [(rho * gx) / norm2, (rho * gy) / norm2];
  }

  function projectLpBall(eps, rho, normType) {
    const x = eps[0];
    const y = eps[1];
    if (normType === "inf") {
      return [
        Math.max(-rho, Math.min(rho, x)),
        Math.max(-rho, Math.min(rho, y)),
      ];
    }
    if (normType === "1") {
      const l1 = Math.abs(x) + Math.abs(y);
      if (l1 <= rho) return [x, y];
      const s = rho / (l1 + 1e-12);
      return [x * s, y * s];
    }
    const l2 = Math.hypot(x, y);
    if (l2 <= rho) return [x, y];
    return [(x * rho) / l2, (y * rho) / l2];
  }

  function computePerturbationPGA(land, x, y, rho, normType, K, rng) {
    if (K <= 1 || normType === "random") {
      const g = land.eval(x, y).grad;
      return computeDualPerturbation(g, rho, normType, rng);
    }
    let ex = 0;
    let ey = 0;
    const step = rho * 0.5;
    for (let k = 0; k < K; k++) {
      const g = land.eval(x + ex, y + ey).grad;
      const gn = Math.hypot(g[0], g[1]);
      if (gn < 1e-12) break;
      const p = projectLpBall([ex + step * (g[0] / gn), ey + step * (g[1] / gn)], rho, normType);
      ex = p[0];
      ey = p[1];
    }
    return [ex, ey];
  }

  function exactWorstCaseBallLoss(land, x, y, rho, normType) {
    let maxL = land.eval(x, y).loss;
    const nAng = 48;
    for (let i = 0; i < nAng; i++) {
      const a = (2 * Math.PI * i) / nAng;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      let rScale = rho;
      if (normType === "inf") {
        rScale = rho / Math.max(Math.abs(ca), Math.abs(sa), 1e-8);
      } else if (normType === "1") {
        rScale = rho / (Math.abs(ca) + Math.abs(sa) + 1e-8);
      }
      const l = land.eval(x + rScale * ca, y + rScale * sa).loss;
      if (l > maxL) maxL = l;
    }
    return maxL;
  }

  function computeFullSecondOrderGrad(land, x, y, rho, normType) {
    const g0 = land.eval(x, y).grad;
    const eps0 = computeDualPerturbation(g0, rho, normType);
    const g1st = land.eval(x + eps0[0], y + eps0[1]).grad;
    // Exact Jacobian d(eps)/dw^T @ g1st via central difference on eps(w)
    const h = 1e-5;
    const epXp = computeDualPerturbation(land.eval(x + h, y).grad, rho, normType);
    const epXm = computeDualPerturbation(land.eval(x - h, y).grad, rho, normType);
    const epYp = computeDualPerturbation(land.eval(x, y + h).grad, rho, normType);
    const epYm = computeDualPerturbation(land.eval(x, y - h).grad, rho, normType);

    const dEpsX_dx = (epXp[0] - epXm[0]) / (2 * h);
    const dEpsY_dx = (epXp[1] - epXm[1]) / (2 * h);
    const dEpsX_dy = (epYp[0] - epYm[0]) / (2 * h);
    const dEpsY_dy = (epYp[1] - epYm[1]) / (2 * h);

    const g2nd = [
      dEpsX_dx * g1st[0] + dEpsY_dx * g1st[1],
      dEpsX_dy * g1st[0] + dEpsY_dy * g1st[1],
    ];
    const gFull = [g1st[0] + g2nd[0], g1st[1] + g2nd[1]];
    const n1 = Math.hypot(g1st[0], g1st[1]);
    const nf = Math.hypot(gFull[0], gFull[1]);
    const cos = n1 > 1e-12 && nf > 1e-12 ? (g1st[0] * gFull[0] + g1st[1] * gFull[1]) / (n1 * nf) : 1.0;
    return { g1st, g2nd, gFull, cos, eps: eps0 };
  }

  function simulate2DTrajectories(opts) {
    const land = LANDSCAPES[opts.landscape];
    const w0 = opts.w0 || land.defaultW0;
    const steps = opts.steps || land.steps;
    const lr = opts.lr;
    const rho = opts.rho;
    const normType = opts.normType;
    const pgaK = opts.pgaK || 1;
    const rng = mulberry32(12345);

    // Pure Algorithm 1 (no momentum) for SGD, SAM-1st, SAM-2nd
    let sx = w0[0], sy = w0[1];
    let ax = w0[0], ay = w0[1];
    let bx = w0[0], by = w0[1];

    const sgd = [];
    const sam = [];
    const sam2nd = [];

    for (let t = 0; t <= steps; t++) {
      // SGD record
      const eS = land.eval(sx, sy);
      const hS = exactHessian2D(land, sx, sy);
      const wMaxS = exactWorstCaseBallLoss(land, sx, sy, rho, normType);
      sgd.push({
        t, x: sx, y: sy,
        loss: eS.loss, grad: eS.grad,
        lamMax: hS.lamMax, sharpness: wMaxS - eS.loss,
        nextX: sx - lr * eS.grad[0], nextY: sy - lr * eS.grad[1],
      });

      // SAM 1st-order record
      const eA = land.eval(ax, ay);
      const hA = exactHessian2D(land, ax, ay);
      const epsA = computePerturbationPGA(land, ax, ay, rho, normType, pgaK, rng);
      const advX = ax + epsA[0], advY = ay + epsA[1];
      const eAdv = land.eval(advX, advY);
      const wMaxA = exactWorstCaseBallLoss(land, ax, ay, rho, normType);
      const secA = computeFullSecondOrderGrad(land, ax, ay, rho, normType);
      sam.push({
        t, x: ax, y: ay,
        advX, advY, eps: epsA,
        loss: eA.loss, grad: eA.grad, gradAdv: eAdv.grad,
        g2nd: secA.g2nd, gFull: secA.gFull, cos12: secA.cos,
        lamMax: hA.lamMax, sharpness: wMaxA - eA.loss,
        sgdStepX: ax - lr * eA.grad[0], sgdStepY: ay - lr * eA.grad[1],
        nextX: ax - lr * eAdv.grad[0], nextY: ay - lr * eAdv.grad[1],
        next2X: ax - lr * secA.gFull[0], next2Y: ay - lr * secA.gFull[1],
      });

      // SAM 2nd-order trajectory
      const eB = land.eval(bx, by);
      const hB = exactHessian2D(land, bx, by);
      const secB = computeFullSecondOrderGrad(land, bx, by, rho, normType === "random" ? "2" : normType);
      sam2nd.push({
        t, x: bx, y: by, loss: eB.loss, lamMax: hB.lamMax,
      });

      if (t < steps) {
        sx = sgd[t].nextX; sy = sgd[t].nextY;
        ax = sam[t].nextX; ay = sam[t].nextY;
        bx = bx - lr * secB.gFull[0]; by = by - lr * secB.gFull[1];
        // Clamp extreme divergence for safe canvas rendering
        sx = Math.max(-5, Math.min(5, sx)); sy = Math.max(-5, Math.min(5, sy));
        ax = Math.max(-5, Math.min(5, ax)); ay = Math.max(-5, Math.min(5, ay));
        bx = Math.max(-5, Math.min(5, bx)); by = Math.max(-5, Math.min(5, by));
      }
    }
    return { sgd, sam, sam2nd, land };
  }

  // ===========================================================================
  // TAB 2: REAL BROWSER NEURAL NETWORK (2 -> 24 -> 24 -> 1 TANH MLP) + HVP
  // ===========================================================================
  function generateDataset2D(kind, nTrain = 180, nTest = 260, labelNoisePct = 0, seed = 42) {
    const rng = mulberry32(seed);
    function sampleRaw(n, addNoiseFlag) {
      const pts = [];
      const half = Math.floor(n / 2);
      for (let i = 0; i < n; i++) {
        const cls = i < half ? 0 : 1;
        let x = 0, y = 0;
        if (kind === "moons") {
          const t = rng() * Math.PI;
          if (cls === 0) {
            x = Math.cos(t) + randn(rng) * 0.14;
            y = Math.sin(t) + randn(rng) * 0.14;
          } else {
            x = 1.0 - Math.cos(t) + randn(rng) * 0.14;
            y = 0.5 - Math.sin(t) + randn(rng) * 0.14;
          }
          x = (x - 0.5) * 1.15;
          y = (y - 0.25) * 1.35;
        } else if (kind === "circles") {
          const r = (cls === 0 ? 0.52 : 1.25) + randn(rng) * 0.11;
          const a = rng() * 2 * Math.PI;
          x = r * Math.cos(a);
          y = r * Math.sin(a);
        } else {
          const idx = cls === 0 ? i : i - half;
          const frac = idx / Math.max(1, half);
          const r = 0.15 + 1.35 * frac;
          const th = frac * 2.5 * Math.PI + (cls === 1 ? Math.PI : 0) + randn(rng) * 0.12;
          x = r * Math.cos(th);
          y = r * Math.sin(th);
        }
        pts.push({ x, y, cleanLabel: cls, label: cls, isNoisy: false });
      }
      if (addNoiseFlag && labelNoisePct > 0) {
        const nFlip = Math.round((n * labelNoisePct) / 100);
        const indices = Array.from({ length: n }, (_, k) => k);
        for (let k = n - 1; k > 0; k--) {
          const j = Math.floor(rng() * (k + 1));
          const tmp = indices[k]; indices[k] = indices[j]; indices[j] = tmp;
        }
        for (let k = 0; k < nFlip; k++) {
          const p = pts[indices[k]];
          p.label = 1 - p.cleanLabel;
          p.isNoisy = true;
        }
      }
      return pts;
    }
    return {
      train: sampleRaw(nTrain, true),
      test: sampleRaw(nTest, false),
    };
  }

  class MLP2D {
    constructor(seed = 7) {
      this.dims = [2, 24, 24, 1];
      const rng = mulberry32(seed);
      // Flat typed Float64Arrays for fast math & HVP
      this.nParams = 2 * 24 + 24 + 24 * 24 + 24 + 24 * 1 + 1; // 697 params
      this.w = new Float64Array(this.nParams);
      let off = 0;
      for (let l = 0; l < 3; l++) {
        const fanIn = this.dims[l];
        const fanOut = this.dims[l + 1];
        const std = Math.sqrt(1.0 / fanIn);
        for (let k = 0; k < fanIn * fanOut; k++) {
          this.w[off++] = randn(rng) * std;
        }
        for (let b = 0; b < fanOut; b++) {
          this.w[off++] = 0.0;
        }
      }
      this.grad = new Float64Array(this.nParams);
      this.backup = new Float64Array(this.nParams);
      this.accGrad = new Float64Array(this.nParams);
    }

    clone() {
      const m = new MLP2D(1);
      m.w.set(this.w);
      return m;
    }

    predictProb(x, y) {
      const w = this.w;
      const d0 = 2, d1 = 24, d2 = 24, d3 = 1;
      const oW1 = 0, ob1 = d0 * d1;
      const oW2 = ob1 + d1, ob2 = oW2 + d1 * d2;
      const oW3 = ob2 + d2, ob3 = oW3 + d2 * d3;

      const h1 = new Float64Array(d1);
      for (let j = 0; j < d1; j++) {
        const s = w[ob1 + j] + w[oW1 + j] * x + w[oW1 + d1 + j] * y;
        h1[j] = Math.tanh(s);
      }
      const h2 = new Float64Array(d2);
      for (let j = 0; j < d2; j++) {
        let s = w[ob2 + j];
        for (let i = 0; i < d1; i++) s += h1[i] * w[oW2 + i * d2 + j];
        h2[j] = Math.tanh(s);
      }
      let logit = w[ob3];
      for (let i = 0; i < d2; i++) logit += h2[i] * w[oW3 + i];
      return 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, logit))));
    }

    computeLossAndGrad(points, startIdx, endIdx, outGrad, wArr) {
      const w = wArr || this.w;
      outGrad.fill(0);
      const d0 = 2, d1 = 24, d2 = 24, d3 = 1;
      const oW1 = 0, ob1 = d0 * d1;
      const oW2 = ob1 + d1, ob2 = oW2 + d1 * d2;
      const oW3 = ob2 + d2, ob3 = oW3 + d2 * d3;

      const h1 = new Float64Array(d1);
      const h2 = new Float64Array(d2);
      const dh2 = new Float64Array(d2);
      const dh1 = new Float64Array(d1);

      let totalLoss = 0;
      const count = endIdx - startIdx;
      for (let pIdx = startIdx; pIdx < endIdx; pIdx++) {
        const pt = points[pIdx];
        // Forward
        for (let j = 0; j < d1; j++) {
          h1[j] = Math.tanh(w[ob1 + j] + w[oW1 + j] * pt.x + w[oW1 + d1 + j] * pt.y);
        }
        for (let j = 0; j < d2; j++) {
          let s = w[ob2 + j];
          for (let i = 0; i < d1; i++) s += h1[i] * w[oW2 + i * d2 + j];
          h2[j] = Math.tanh(s);
        }
        let logit = w[ob3];
        for (let i = 0; i < d2; i++) logit += h2[i] * w[oW3 + i];
        const prob = 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, logit))));
        totalLoss += -(pt.label * Math.log(prob + 1e-12) + (1 - pt.label) * Math.log(1 - prob + 1e-12));

        // Backward
        const dLogit = prob - pt.label;
        outGrad[ob3] += dLogit;
        for (let i = 0; i < d2; i++) {
          outGrad[oW3 + i] += h2[i] * dLogit;
          dh2[i] = dLogit * w[oW3 + i] * (1.0 - h2[i] * h2[i]);
        }
        for (let j = 0; j < d2; j++) outGrad[ob2 + j] += dh2[j];
        dh1.fill(0);
        for (let i = 0; i < d1; i++) {
          const hi = h1[i];
          const rowOff = oW2 + i * d2;
          let acc = 0;
          for (let j = 0; j < d2; j++) {
            outGrad[rowOff + j] += hi * dh2[j];
            acc += dh2[j] * w[rowOff + j];
          }
          dh1[i] = acc * (1.0 - hi * hi);
        }
        for (let j = 0; j < d1; j++) {
          const dz1 = dh1[j];
          outGrad[ob1 + j] += dz1;
          outGrad[oW1 + j] += pt.x * dz1;
          outGrad[oW1 + d1 + j] += pt.y * dz1;
        }
      }
      const invN = 1.0 / Math.max(1, count);
      for (let k = 0; k < this.nParams; k++) outGrad[k] *= invN;
      return totalLoss * invN;
    }

    stepSGD(points, lr) {
      this.computeLossAndGrad(points, 0, points.length, this.grad, this.w);
      for (let k = 0; k < this.nParams; k++) {
        this.w[k] -= lr * this.grad[k];
      }
    }

    stepSAM(points, lr, rho, mSize = 0) {
      const N = points.length;
      if (!mSize || mSize >= N) {
        // Standard full-batch Algorithm 1
        this.computeLossAndGrad(points, 0, N, this.grad, this.w);
        let norm2 = 0;
        for (let k = 0; k < this.nParams; k++) norm2 += this.grad[k] * this.grad[k];
        const scale = rho / (Math.sqrt(norm2) + 1e-12);
        this.backup.set(this.w);
        for (let k = 0; k < this.nParams; k++) {
          this.w[k] += scale * this.grad[k];
        }
        this.computeLossAndGrad(points, 0, N, this.grad, this.w);
        for (let k = 0; k < this.nParams; k++) {
          this.w[k] = this.backup[k] - lr * this.grad[k];
        }
        return;
      }

      // m-Sharpness: disjoint micro-batches of size m
      const nChunks = Math.max(1, Math.floor(N / mSize));
      this.backup.set(this.w);
      this.accGrad.fill(0);
      const invChunks = 1.0 / nChunks;

      for (let c = 0; c < nChunks; c++) {
        const sIdx = c * mSize;
        const eIdx = c === nChunks - 1 ? N : (c + 1) * mSize;
        this.computeLossAndGrad(points, sIdx, eIdx, this.grad, this.backup);
        let norm2 = 0;
        for (let k = 0; k < this.nParams; k++) norm2 += this.grad[k] * this.grad[k];
        const scale = rho / (Math.sqrt(norm2) + 1e-12);
        for (let k = 0; k < this.nParams; k++) {
          this.w[k] = this.backup[k] + scale * this.grad[k];
        }
        this.computeLossAndGrad(points, sIdx, eIdx, this.grad, this.w);
        for (let k = 0; k < this.nParams; k++) {
          this.accGrad[k] += this.grad[k] * invChunks;
        }
      }
      for (let k = 0; k < this.nParams; k++) {
        this.w[k] = this.backup[k] - lr * this.accGrad[k];
      }
    }

    evaluateAccuracy(points, useCleanLabel = true) {
      let corr = 0;
      for (let i = 0; i < points.length; i++) {
        const pred = this.predictProb(points[i].x, points[i].y) >= 0.5 ? 1 : 0;
        const target = useCleanLabel ? points[i].cleanLabel : points[i].label;
        if (pred === target) corr++;
      }
      return corr / Math.max(1, points.length);
    }

    estimateTopHessianEigenvalue(points, nIter = 12) {
      const rng = mulberry32(991);
      const n = this.nParams;
      const v = new Float64Array(n);
      const gp = new Float64Array(n);
      const gm = new Float64Array(n);
      const wp = new Float64Array(n);
      const wm = new Float64Array(n);
      const hv = new Float64Array(n);

      let vn = 0;
      for (let k = 0; k < n; k++) {
        v[k] = randn(rng);
        vn += v[k] * v[k];
      }
      vn = Math.sqrt(vn) + 1e-12;
      for (let k = 0; k < n; k++) v[k] /= vn;

      const delta = 1e-4;
      let lam = 0;
      for (let it = 0; it < nIter; it++) {
        for (let k = 0; k < n; k++) {
          wp[k] = this.w[k] + delta * v[k];
          wm[k] = this.w[k] - delta * v[k];
        }
        this.computeLossAndGrad(points, 0, points.length, gp, wp);
        this.computeLossAndGrad(points, 0, points.length, gm, wm);
        let dot = 0;
        let hn = 0;
        for (let k = 0; k < n; k++) {
          hv[k] = (gp[k] - gm[k]) / (2 * delta);
          dot += v[k] * hv[k];
          hn += hv[k] * hv[k];
        }
        lam = dot;
        hn = Math.sqrt(hn) + 1e-12;
        for (let k = 0; k < n; k++) v[k] = hv[k] / hn;
      }
      return lam;
    }
  }

  // ===========================================================================
  // TAB 3: PAC-BAYESIAN THEOREM 2 & MONTE CARLO GAUSSIAN SAMPLING
  // ===========================================================================
  function pacBayesComplexity(wNorm, rho, k, n, delta = 0.05) {
    const r = Math.max(rho, 1e-4);
    const inner = 1.0 + ((wNorm * wNorm) / (r * r)) * Math.pow(1.0 + Math.sqrt(Math.log(n) / k), 2);
    const numer = k * Math.log(inner) + 4.0 * Math.log(n / delta) + 8.0 * Math.log(6.0 * n + 3.0 * k);
    return Math.sqrt(numer / Math.max(1, n - 1));
  }

  function samplePacBayesClouds(rho, seed = 42) {
    const rng = mulberry32(seed);
    const land = LANDSCAPES.doublewell;
    // Sharp minimum near (-1.09, -0.15), Flat minimum near (+1.09, +0.15)
    const sharpCenter = [-1.09, -0.15];
    const flatCenter = [1.09, 0.15];
    const M = 140;
    // Laurent-Massart sigma for 2D illustrated radius rho
    const sigma = rho / Math.sqrt(2.0 * (1.0 + Math.sqrt(Math.log(10) / 2.0)));

    function evalCloud(center) {
      const pts = [];
      let sumL = 0;
      let insideCount = 0;
      let maxInBall = land.eval(center[0], center[1]).loss;
      for (let i = 0; i < M; i++) {
        const dx = randn(rng) * sigma;
        const dy = randn(rng) * sigma;
        const dist = Math.hypot(dx, dy);
        const l = land.eval(center[0] + dx, center[1] + dy).loss;
        sumL += l;
        if (dist <= rho) {
          insideCount++;
          if (l > maxInBall) maxInBall = l;
        }
        pts.push({ dx, dy, dist, loss: l, inside: dist <= rho });
      }
      const worstAnalytical = exactWorstCaseBallLoss(land, center[0], center[1], rho, "2");
      return {
        center,
        pts,
        expectedLoss: sumL / M,
        worstLoss: Math.max(maxInBall, worstAnalytical),
        insideFrac: insideCount / M,
        centerLoss: land.eval(center[0], center[1]).loss,
      };
    }

    return {
      sharp: evalCloud(sharpCenter),
      flat: evalCloud(flatCenter),
      sigma,
    };
  }

  SAMDemo.Math = {
    LANDSCAPES,
    exactHessian2D,
    computeDualPerturbation,
    simulate2DTrajectories,
    generateDataset2D,
    MLP2D,
    pacBayesComplexity,
    samplePacBayesClouds,
  };
})(window);
