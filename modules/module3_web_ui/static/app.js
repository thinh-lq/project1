/* MC-FCM Studio Frontend Logic */

const CLUSTER_COLORS = [
  "#2563eb", "#e11d48", "#059669", "#d97706",
  "#7c3aed", "#0891b2", "#db2777", "#65a30d",
  "#ea580c", "#4f46e5"
];

const state = {
  datasetsList: [],
  currentDataset: {
    name: "",
    X: [],
    y: null,
    featureNames: ["X1", "X2"],
    source: "builtin"
  },
  uploadedRawText: null,
  manualRows: [
    [1.8, 2.2, 0], [2.1, 2.5, 0], [1.9, 2.7, 0], [2.3, 2.1, 0], [2.0, 2.4, 0],
    [5.8, 2.4, 1], [6.4, 3.0, 1], [6.1, 2.1, 1], [6.8, 2.9, 1], [5.5, 3.2, 1],
    [3.8, 6.0, 2], [4.2, 6.5, 2], [3.6, 6.7, 2], [4.5, 6.1, 2], [4.0, 5.8, 2],
    [4.0, 2.7, 0], [4.3, 3.1, 1], [8.5, 6.5, 2]
  ],
  mode: "compare", // "compare" | "mcfcm" | "fcm"
  customM: null,
  lastResult: null,
  canvasTransforms: {}
};

// --- Helpers ---
const $ = (id) => document.getElementById(id);

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Lỗi tải dữ liệu");
  return data;
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Lỗi xử lý yêu cầu");
  return data;
}

// --- Initialization ---
async function init() {
  bindEvents();
  renderManualTable();
  try {
    const res = await apiGet("/api/datasets");
    state.datasetsList = res.datasets;
    const sel = $("select-dataset");
    sel.innerHTML = "";
    res.datasets.forEach((ds) => {
      const opt = document.createElement("option");
      opt.value = ds.id;
      opt.textContent = ds.name;
      sel.appendChild(opt);
    });
    await loadBuiltin("synthetic_2d", true);
    await runClustering();
  } catch (err) {
    showError(err.message);
  }
}

async function loadBuiltin(id, applyRecommended = true) {
  const ds = await apiGet(`/api/datasets/${id}`);
  state.currentDataset = {
    id: ds.id,
    name: ds.name,
    X: ds.X,
    y: ds.y,
    featureNames: ds.feature_names,
    recommendedParams: ds.recommended_params,
    defaultC: ds.default_c,
    source: "builtin"
  };
  state.customM = null;
  $("dataset-desc").textContent = ds.description;
  updateDatasetBadge();
  if (applyRecommended) {
    applyRecommendedParams();
  }
}

function applyRecommendedParams() {
  const ds = state.currentDataset;
  if (!ds.recommendedParams) return;
  setC(ds.defaultC || 3);
  setM(ds.recommendedParams.m ?? 2.0);
  $("input-ml").value = ds.recommendedParams.m_L ?? 1.2;
  $("input-mu").value = ds.recommendedParams.m_U ?? 5.0;
  setAlpha(ds.recommendedParams.alpha ?? 1.0);
}

function updateDatasetBadge() {
  const { X, y } = state.currentDataset;
  const n = X.length;
  const d = n > 0 ? X[0].length : 0;
  const lbl = y ? " • Có nhãn" : " • Không nhãn";
  $("dataset-badge").textContent = `${n} mẫu × ${d} chiều${lbl}`;
}

function setC(val) {
  const v = Math.max(2, parseInt(val, 10) || 2);
  $("input-c").value = v;
  $("range-c").value = Math.min(10, v);
  $("val-c").textContent = v;
}

function setM(val) {
  const v = Math.max(1.05, parseFloat(val) || 2.0);
  $("input-m").value = v;
  $("range-m").value = Math.min(10, v);
  $("val-m").textContent = v.toFixed(1);
}

function setAlpha(val) {
  const v = Math.max(0.05, parseFloat(val) || 1.0);
  $("input-alpha").value = v;
  $("range-alpha").value = Math.min(10, v);
  $("val-alpha").textContent = v.toFixed(1);
}

function updateModeUI() {
  document.querySelectorAll("#mode-segmented .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === state.mode);
  });

  const boxFcm = $("box-fcm-params");
  const boxMc = $("box-mcfcm-params");
  const hint = $("mode-hint");

  if (state.mode === "compare") {
    boxFcm.classList.remove("hidden");
    boxMc.classList.remove("hidden");
    hint.innerHTML = "Chạy đồng thời <strong>FCM chuẩn</strong> (1 hệ số m cố định) và <strong>MC-FCM</strong> (mỗi phần tử có m<sub>i</sub> riêng) trên cùng tâm khởi tạo để so sánh trực tiếp.";
  } else if (state.mode === "mcfcm") {
    boxFcm.classList.add("hidden");
    boxMc.classList.remove("hidden");
    hint.innerHTML = "Chạy thuật toán <strong>MC-FCM</strong> (đề xuất trong bài báo): mỗi phần tử X<sub>i</sub> có hệ số mờ hóa m<sub>i</sub> riêng dựa trên mật độ lân cận.";
  } else {
    boxFcm.classList.remove("hidden");
    boxMc.classList.add("hidden");
    hint.innerHTML = "Chạy <strong>FCM chuẩn</strong>: tất cả phần tử dùng chung 1 tham số m cố định (không thay đổi m theo từng phần tử).";
  }
}

// --- Manual Data Editor ---
function renderManualTable() {
  const tbody = $("manual-table").querySelector("tbody");
  tbody.innerHTML = "";
  state.manualRows.forEach((row, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${idx + 1}</td>
      <td><input type="number" step="0.1" value="${row[0]}" data-r="${idx}" data-c="0" /></td>
      <td><input type="number" step="0.1" value="${row[1]}" data-r="${idx}" data-c="1" /></td>
      <td><input type="text" value="${row[2] === null || row[2] === undefined ? "" : row[2]}" data-r="${idx}" data-c="2" placeholder="-" /></td>
      <td><button type="button" class="btn btn-ghost btn-xs" data-del="${idx}">✕</button></td>
    `;
    tbody.appendChild(tr);
  });
}

function applyManualData() {
  if (state.manualRows.length < 3) {
    showError("Cần ít nhất 3 điểm dữ liệu nhập tay.");
    return;
  }
  const X = state.manualRows.map((r) => [parseFloat(r[0]) || 0, parseFloat(r[1]) || 0]);
  const hasLabels = state.manualRows.every((r) => r[2] !== "" && r[2] !== null && r[2] !== undefined);
  let y = null;
  if (hasLabels) {
    const uniq = [...new Set(state.manualRows.map((r) => String(r[2])))].sort();
    y = state.manualRows.map((r) => uniq.indexOf(String(r[2])));
  }
  state.currentDataset = {
    id: "manual",
    name: "Dữ liệu nhập thủ công (2D)",
    X,
    y,
    featureNames: ["X1", "X2"],
    source: "manual"
  };
  state.customM = null;
  updateDatasetBadge();
  showError("");
}

// --- CSV Upload ---
async function parseUploadedFile() {
  if (!state.uploadedRawText) return;
  const hasHeader = $("chk-has-header").checked;
  const lblSel = $("select-label-col").value;
  const labelCol = lblSel === "auto" ? null : (lblSel === "none" ? -1 : parseInt(lblSel, 10));

  try {
    const res = await apiPost("/api/parse-csv", {
      text: state.uploadedRawText,
      has_header: hasHeader ? true : null,
      label_column: labelCol === -1 ? null : labelCol
    });
    // Populate label column dropdown with real headers
    const sel = $("select-label-col");
    const prevVal = sel.value;
    sel.innerHTML = `<option value="auto">Tự động nhận diện</option><option value="none">Không có nhãn</option>`;
    res.all_headers.forEach((h, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `Cột ${i + 1}: ${h}`;
      sel.appendChild(opt);
    });
    if (prevVal && [...sel.options].some((o) => o.value === prevVal)) {
      sel.value = prevVal;
    }

    state.currentDataset = {
      id: "uploaded",
      name: "Dữ liệu tải lên từ file",
      X: res.X,
      y: lblSel === "none" ? null : res.y,
      featureNames: res.feature_names,
      source: "upload"
    };
    state.customM = null;
    updateDatasetBadge();
    $("upload-status").textContent = `Đã đọc thành công ${res.n_samples} mẫu × ${res.n_features} thuộc tính` +
      (res.y && lblSel !== "none" ? ` (nhãn: cột ${res.label_column + 1})` : " (không có nhãn)");
    showError("");
  } catch (err) {
    showError(err.message);
  }
}

// --- Core Run Clustering ---
async function runClustering(useCustomM = false) {
  showError("");
  const { X, y } = state.currentDataset;
  if (!X || X.length < 2) {
    showError("Chưa có dữ liệu đầu vào hợp lệ.");
    return;
  }

  const nClusters = parseInt($("input-c").value, 10);
  const m = parseFloat($("input-m").value);
  const mL = parseFloat($("input-ml").value);
  const mU = parseFloat($("input-mu").value);
  const alpha = parseFloat($("input-alpha").value);
  const epsilon = parseFloat($("input-eps").value);
  const maxIter = parseInt($("input-maxiter").value, 10);
  const initMethod = $("select-init").value;
  const seed = $("input-seed").value;
  const normalization = $("select-norm").value;

  if (mL <= 1.0) return showError("m_L phải lớn hơn 1.0");
  if (mU < mL) return showError("m_U phải lớn hơn hoặc bằng m_L");
  if (nClusters >= X.length) return showError("Số cụm C phải nhỏ hơn số lượng phần tử N.");

  const payload = {
    X,
    y,
    n_clusters: nClusters,
    mode: state.mode,
    m,
    m_L: mL,
    m_U: mU,
    alpha,
    epsilon,
    max_iter: maxIter,
    init_method: initMethod,
    seed: seed === "" ? null : parseInt(seed, 10),
    normalization,
    custom_m: useCustomM && state.customM && state.customM.length === X.length ? state.customM : null
  };

  try {
    $("btn-run").disabled = true;
    $("btn-run-top").disabled = true;
    $("btn-run").textContent = "Đang tính toán...";

    const result = await apiPost("/api/cluster", payload);
    state.lastResult = result;
    if (result.mcfcm) {
      state.customM = [...result.mcfcm.m_values];
    }
    $("btn-export-csv").disabled = false;
    renderAll(result);
  } catch (err) {
    showError(err.message);
  } finally {
    $("btn-run").disabled = false;
    $("btn-run-top").disabled = false;
    $("btn-run").textContent = "▶ Chạy thuật toán phân cụm";
  }
}

// --- Render All Results ---
function renderAll(res) {
  renderCompareBanner(res);
  renderMetrics(res);
  renderScatterSection(res);
  renderMDistribution(res);
  renderFig1Curve();
  renderConvergenceCharts(res);
  renderResultsTable(res);
}

function renderCompareBanner(res) {
  const banner = $("compare-banner");
  if (res.mode === "compare" && res.comparison) {
    const { changed_count, changed_ratio } = res.comparison;
    const pct = (changed_ratio * 100).toFixed(1);
    const fIter = res.fcm.iterations;
    const mIter = res.mcfcm.iterations;
    banner.innerHTML = `
      <div>
        <strong>Kết quả so sánh FCM vs MC-FCM (cùng tâm khởi tạo):</strong>
        Có <strong>${changed_count}/${res.n_samples} điểm (${pct}%)</strong> thay đổi cụm khi chuyển từ 1 hệ số m cố định sang đa hệ số m<sub>i</sub>.
      </div>
      <div class="meta-text">
        Số vòng lặp: FCM = <strong>${fIter}</strong> | MC-FCM = <strong>${mIter}</strong>
      </div>
    `;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
}

function renderMetrics(res) {
  const keys = [
    { key: "DB", lowerBetter: true },
    { key: "ASWC", lowerBetter: false },
    { key: "PBM", lowerBetter: false },
    { key: "RI", lowerBetter: false },
    { key: "MA", lowerBetter: false }
  ];

  if (res.mode === "compare") {
    $("run-summary-meta").textContent = `N = ${res.n_samples}, d = ${res.n_features}, C = ${res.n_clusters} • So sánh trực tiếp`;
  } else {
    const run = res.mcfcm || res.fcm;
    $("run-summary-meta").textContent =
      `${run.algorithm} • ${run.iterations} vòng lặp (${run.converged ? "đã hội tụ" : "đạt giới hạn"}) • J = ${run.final_objective.toFixed(4)}`;
  }

  keys.forEach(({ key, lowerBetter }) => {
    const el = $(`metric-${key}`);
    if (res.mode === "compare") {
      const fv = res.fcm.metrics[key];
      const mv = res.mcfcm.metrics[key];
      if (fv === null && mv === null) {
        el.innerHTML = `<span class="meta-text">Cần nhãn gốc</span>`;
        return;
      }
      const diff = mv - fv;
      const mcBetter = lowerBetter ? mv < fv : mv > fv;
      const tie = Math.abs(diff) < 1e-6;
      const sign = diff > 0 ? "+" : "";
      const badgeClass = tie ? "delta-tie" : (mcBetter ? "delta-good" : "delta-bad");
      const badgeText = tie ? "Bằng nhau" : (mcBetter ? `MC-FCM tốt hơn (${sign}${diff.toFixed(4)})` : `FCM tốt hơn (${sign}${diff.toFixed(4)})`);

      el.innerHTML = `
        <div class="metric-compare">
          <div class="metric-row"><span>FCM:</span><span class="${!mcBetter && !tie ? "win-val" : ""}">${fv.toFixed(4)}</span></div>
          <div class="metric-row"><span>MC-FCM:</span><span class="${mcBetter && !tie ? "win-val" : ""}">${mv.toFixed(4)}</span></div>
          <span class="delta-badge ${badgeClass}">${badgeText}</span>
        </div>
      `;
    } else {
      const run = res.mcfcm || res.fcm;
      const v = run.metrics[key];
      el.innerHTML = v === null ? `<span class="meta-text">Cần nhãn gốc</span>` : v.toFixed(4);
    }
  });
}

// --- Canvas Scatter Plot ---
function renderScatterSection(res) {
  const container = $("scatter-container");
  const wrapFcm = $("wrap-canvas-fcm");
  const wrapMc = $("wrap-canvas-mcfcm");
  const pcaNotice = $("pca-notice");
  const lblHighlight = $("lbl-highlight-changed");

  if (res.n_features > 2) {
    const p1 = (res.pca_explained_variance[0] * 100).toFixed(1);
    const p2 = (res.pca_explained_variance[1] * 100).toFixed(1);
    pcaNotice.textContent = `Dữ liệu có ${res.n_features} chiều — biểu đồ đang chiếu xuống 2D bằng PCA (PC1: ${p1}%, PC2: ${p2}% phương sai). Các thuật toán & độ đo vẫn tính trên đầy đủ ${res.n_features} chiều.`;
    pcaNotice.classList.remove("hidden");
  } else {
    pcaNotice.classList.add("hidden");
  }

  const changedSet = new Set(res.comparison ? res.comparison.changed_indices : []);
  const highlightChanged = $("chk-highlight-changed").checked;
  const sizeByM = $("chk-size-by-m").checked;

  if (res.mode === "compare") {
    container.classList.remove("single-col");
    wrapFcm.classList.remove("hidden");
    wrapMc.classList.remove("hidden");
    lblHighlight.classList.remove("hidden");

    $("title-fcm-meta").textContent = `m = ${res.fcm.m_values[0]} • ${res.fcm.iterations} vòng lặp`;
    $("title-mcfcm-meta").textContent = `m_i ∈ [${Math.min(...res.mcfcm.m_values).toFixed(2)}, ${Math.max(...res.mcfcm.m_values).toFixed(2)}] • ${res.mcfcm.iterations} vòng lặp`;

    drawScatter("canvas-fcm", res.points_2d, res.fcm, null, highlightChanged ? changedSet : null, false);
    drawScatter("canvas-mcfcm", res.points_2d, res.mcfcm, res.comparison.mcfcm_to_fcm_map, highlightChanged ? changedSet : null, sizeByM);
  } else if (res.mode === "fcm") {
    container.classList.add("single-col");
    wrapFcm.classList.remove("hidden");
    wrapMc.classList.add("hidden");
    lblHighlight.classList.add("hidden");
    $("title-fcm-meta").textContent = `m = ${res.fcm.m_values[0]} • ${res.fcm.iterations} vòng lặp`;
    drawScatter("canvas-fcm", res.points_2d, res.fcm, null, null, false);
  } else {
    container.classList.add("single-col");
    wrapFcm.classList.add("hidden");
    wrapMc.classList.remove("hidden");
    lblHighlight.classList.add("hidden");
    $("title-mcfcm-meta").textContent = `m_i ∈ [${Math.min(...res.mcfcm.m_values).toFixed(2)}, ${Math.max(...res.mcfcm.m_values).toFixed(2)}] • ${res.mcfcm.iterations} vòng lặp`;
    drawScatter("canvas-mcfcm", res.points_2d, res.mcfcm, null, null, sizeByM);
  }

  // Legend
  const legend = $("cluster-legend");
  legend.innerHTML = "";
  for (let k = 0; k < res.n_clusters; k++) {
    const color = CLUSTER_COLORS[k % CLUSTER_COLORS.length];
    const item = document.createElement("span");
    item.className = "legend-item";
    item.innerHTML = `<span class="legend-dot" style="background:${color}"></span>Cụm ${k + 1}`;
    legend.appendChild(item);
  }
  const starItem = document.createElement("span");
  starItem.className = "legend-item";
  starItem.innerHTML = `<strong>★</strong> Tâm cụm V<sub>k</sub>`;
  legend.appendChild(starItem);
  if (res.mode === "compare" && highlightChanged) {
    const chItem = document.createElement("span");
    chItem.className = "legend-item";
    chItem.innerHTML = `<span class="legend-dot" style="border:2px solid #0f172a;background:#fde047"></span>Điểm đổi cụm`;
    legend.appendChild(chItem);
  }
}

function drawScatter(canvasId, points2d, runData, colorMap, changedSet, sizeByM) {
  const canvas = $(canvasId);
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const pad = 42;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const allX = points2d.map((p) => p[0]).concat(runData.centroids_2d.map((c) => c[0]));
  const allY = points2d.map((p) => p[1]).concat(runData.centroids_2d.map((c) => c[1]));
  let minX = Math.min(...allX), maxX = Math.max(...allX);
  let minY = Math.min(...allY), maxY = Math.max(...allY);
  if (maxX === minX) { minX -= 1; maxX += 1; }
  if (maxY === minY) { minY -= 1; maxY += 1; }
  const dx = (maxX - minX) * 0.1;
  const dy = (maxY - minY) * 0.1;
  minX -= dx; maxX += dx; minY -= dy; maxY += dy;

  const toPx = (x) => pad + ((x - minX) / (maxX - minX)) * (W - 2 * pad);
  const toPy = (y) => H - pad - ((y - minY) / (maxY - minY)) * (H - 2 * pad);
  const fromPx = (px) => minX + ((px - pad) / (W - 2 * pad)) * (maxX - minX);
  const fromPy = (py) => minY + ((H - pad - py) / (H - 2 * pad)) * (maxY - minY);

  state.canvasTransforms[canvasId] = { toPx, toPy, fromPx, fromPy, points2d, runData, colorMap };

  // Grid lines
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const gx = pad + (i / 5) * (W - 2 * pad);
    const gy = pad + (i / 5) * (H - 2 * pad);
    ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, H - pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
  }

  // Axes
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI";
  ctx.textAlign = "center";
  ctx.fillText(minX.toFixed(1), pad, H - 14);
  ctx.fillText(maxX.toFixed(1), W - pad, H - 14);
  ctx.textAlign = "right";
  ctx.fillText(minY.toFixed(1), pad - 6, H - pad + 4);
  ctx.fillText(maxY.toFixed(1), pad - 6, pad + 4);

  const mVals = runData.m_values;
  const minM = Math.min(...mVals);
  const maxM = Math.max(...mVals);

  // Draw data points
  points2d.forEach((pt, i) => {
    const px = toPx(pt[0]);
    const py = toPy(pt[1]);
    const rawCluster = runData.labels[i];
    const colorIdx = colorMap ? (colorMap[rawCluster] ?? rawCluster) : rawCluster;
    const color = CLUSTER_COLORS[colorIdx % CLUSTER_COLORS.length];

    let r = 4.6;
    if (sizeByM && maxM > minM) {
      r = 3.5 + ((mVals[i] - minM) / (maxM - minM)) * 6.0;
    }

    // Highlight changed points
    if (changedSet && changedSet.has(i)) {
      ctx.beginPath();
      ctx.arc(px, py, r + 4.2, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(250, 204, 21, 0.55)";
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "#0f172a";
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.86;
    ctx.fill();
    ctx.globalAlpha = 1.0;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
  });

  // Draw centroids as stars
  runData.centroids_2d.forEach((c, k) => {
    const px = toPx(c[0]);
    const py = toPy(c[1]);
    const colorIdx = colorMap ? (colorMap[k] ?? k) : k;
    const color = CLUSTER_COLORS[colorIdx % CLUSTER_COLORS.length];
    drawStar(ctx, px, py, 5, 11, 5, color, "#0f172a");
  });
}

function drawStar(ctx, cx, cy, spikes, outerR, innerR, fill, stroke) {
  let rot = (Math.PI / 2) * 3;
  const step = Math.PI / spikes;
  ctx.beginPath();
  ctx.moveTo(cx, cy - outerR);
  for (let i = 0; i < spikes; i++) {
    ctx.lineTo(cx + Math.cos(rot) * outerR, cy + Math.sin(rot) * outerR);
    rot += step;
    ctx.lineTo(cx + Math.cos(rot) * innerR, cy + Math.sin(rot) * innerR);
    rot += step;
  }
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = stroke;
  ctx.stroke();
}

// --- Chart: m_i Distribution (Eq. 4) ---
function renderMDistribution(res) {
  const canvas = $("canvas-m-dist");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 48;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const mc = res.mcfcm;
  if (!mc || !mc.delta_star) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("Chọn chế độ MC-FCM hoặc So sánh để xem phân bố m_i.", W / 2, H / 2);
    $("m-stats-meta").textContent = "";
    return;
  }

  const deltas = mc.delta_star;
  const ms = mc.m_values;
  const minD = Math.min(...deltas), maxD = Math.max(...deltas);
  const minM = Math.min(...ms), maxM = Math.max(...ms);
  const meanM = ms.reduce((a, b) => a + b, 0) / ms.length;
  $("m-stats-meta").textContent = `min=${minM.toFixed(2)}, mean=${meanM.toFixed(2)}, max=${maxM.toFixed(2)}`;

  const padD = (maxD - minD) * 0.08 || 1;
  const padM = (maxM - minM) * 0.1 || 0.5;
  const x0 = minD - padD, x1 = maxD + padD;
  const y0 = Math.max(1.0, minM - padM), y1 = maxM + padM;

  const toX = (v) => pad + ((v - x0) / (x1 - x0)) * (W - 2 * pad);
  const toY = (v) => H - pad - ((v - y0) / (y1 - y0)) * (H - 2 * pad);

  // Axes
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  ctx.fillStyle = "#475569";
  ctx.font = "11px Segoe UI";
  ctx.textAlign = "center";
  ctx.fillText("Tổng khoảng cách lân cận δ_i* (Mật độ cao → thấp)", W / 2, H - 10);
  ctx.save();
  ctx.translate(14, H / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Hệ số mờ hóa m_i", 0, 0);
  ctx.restore();

  // Points
  deltas.forEach((d, i) => {
    const color = CLUSTER_COLORS[mc.labels[i] % CLUSTER_COLORS.length];
    ctx.beginPath();
    ctx.arc(toX(d), toY(ms[i]), 3.8, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.8;
    ctx.fill();
    ctx.globalAlpha = 1.0;
  });

  // Labels min/max
  ctx.fillStyle = "#64748b";
  ctx.textAlign = "right";
  ctx.fillText(y0.toFixed(2), pad - 6, H - pad + 4);
  ctx.fillText(y1.toFixed(2), pad - 6, pad + 4);
}

// --- Chart: Paper Figure 1 (Membership U vs Relative Distance for different m) ---
function renderFig1Curve() {
  const canvas = $("canvas-fig1");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 48;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const toX = (r) => pad + r * (W - 2 * pad);
  const toY = (u) => H - pad - u * (H - 2 * pad);

  ctx.strokeStyle = "#f1f5f9";
  for (let i = 1; i < 5; i++) {
    const gx = toX(i / 5);
    const gy = toY(i / 5);
    ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, H - pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
  }
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);

  const mL = parseFloat($("input-ml").value) || 1.2;
  const mFixed = parseFloat($("input-m").value) || 2.0;
  const mU = parseFloat($("input-mu").value) || 5.0;
  const curves = [
    { m: mL, label: `m_L = ${mL}`, color: "#059669" },
    { m: mFixed, label: `m = ${mFixed}`, color: "#2563eb" },
    { m: mU, label: `m_U = ${mU}`, color: "#e11d48" }
  ];

  curves.forEach(({ m, label, color }, idx) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    for (let s = 0; s <= 200; s++) {
      const r = s / 200; // relative distance d1 / (d1 + d2)
      let u = 0.5;
      if (r <= 1e-6) u = 1.0;
      else if (r >= 1 - 1e-6) u = 0.0;
      else u = 1.0 / (1.0 + Math.pow(r / (1.0 - r), 2.0 / (m - 1.0)));
      const px = toX(r);
      const py = toY(u);
      if (s === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Legend
    ctx.fillStyle = color;
    ctx.fillRect(W - pad - 110, pad + 10 + idx * 18, 12, 3);
    ctx.fillStyle = "#0f172a";
    ctx.font = "11.5px Segoe UI";
    ctx.textAlign = "left";
    ctx.fillText(label, W - pad - 92, pad + 15 + idx * 18);
  });

  ctx.fillStyle = "#475569";
  ctx.font = "11px Segoe UI";
  ctx.textAlign = "center";
  ctx.fillText("Khoảng cách tương đối d1 / (d1 + d2)", W / 2, H - 10);
  ctx.fillText("0", pad, H - pad + 15);
  ctx.fillText("0.5", toX(0.5), H - pad + 15);
  ctx.fillText("1", W - pad, H - pad + 15);
}

// --- Charts: Convergence ---
function renderConvergenceCharts(res) {
  const seriesObj = [];
  const seriesShift = [];
  if (res.fcm) {
    seriesObj.push({ label: "FCM", color: "#2563eb", data: res.fcm.objective_history });
    seriesShift.push({ label: "FCM", color: "#2563eb", data: res.fcm.shift_history.map((v) => Math.log10(Math.max(v, 1e-12))) });
  }
  if (res.mcfcm) {
    seriesObj.push({ label: "MC-FCM", color: "#7c3aed", data: res.mcfcm.objective_history });
    seriesShift.push({ label: "MC-FCM", color: "#7c3aed", data: res.mcfcm.shift_history.map((v) => Math.log10(Math.max(v, 1e-12))) });
  }
  drawLineChart("canvas-obj", seriesObj, "Vòng lặp", "J(U, V)");
  drawLineChart("canvas-shift", seriesShift, "Vòng lặp", "log10 ||ΔV||");
}

function drawLineChart(canvasId, seriesList, xLabel, yLabel) {
  const canvas = $(canvasId);
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 48;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  if (!seriesList.length) return;
  const maxLen = Math.max(...seriesList.map((s) => s.data.length), 2);
  const allVals = seriesList.flatMap((s) => s.data);
  let minY = Math.min(...allVals), maxY = Math.max(...allVals);
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const dy = (maxY - minY) * 0.08;
  minY -= dy; maxY += dy;

  const toX = (i) => pad + (i / Math.max(1, maxLen - 1)) * (W - 2 * pad);
  const toY = (v) => H - pad - ((v - minY) / (maxY - minY)) * (H - 2 * pad);

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);

  seriesList.forEach((s, idx) => {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.2;
    s.data.forEach((v, i) => {
      const px = toX(i);
      const py = toY(v);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.fillStyle = s.color;
    ctx.fillRect(W - pad - 95, pad + 10 + idx * 18, 12, 3);
    ctx.fillStyle = "#0f172a";
    ctx.font = "11.5px Segoe UI";
    ctx.textAlign = "left";
    ctx.fillText(`${s.label} (${s.data.length})`, W - pad - 78, pad + 15 + idx * 18);
  });

  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, W / 2, H - 10);
  ctx.textAlign = "right";
  ctx.fillText(minY.toFixed(2), pad - 6, H - pad + 4);
  ctx.fillText(maxY.toFixed(2), pad - 6, pad + 4);
}

// --- Detailed Results Table ---
function renderResultsTable(res) {
  const table = $("results-table");
  const thead = table.querySelector("thead");
  const tbody = table.querySelector("tbody");
  const primaryRun = res.mcfcm || res.fcm;
  const allowEditM = $("chk-custom-m").checked && !!res.mcfcm;
  const changedSet = new Set(res.comparison ? res.comparison.changed_indices : []);

  // Filter controls
  const filterCluster = $("filter-cluster");
  const prevFilter = filterCluster.value;
  filterCluster.innerHTML = `<option value="all">Tất cả cụm (${res.n_samples})</option>`;
  for (let k = 0; k < res.n_clusters; k++) {
    const cnt = primaryRun.cluster_sizes[k] || 0;
    filterCluster.innerHTML += `<option value="${k}">Cụm ${k + 1} (${cnt} điểm)</option>`;
  }
  if ([...filterCluster.options].some((o) => o.value === prevFilter)) {
    filterCluster.value = prevFilter;
  }

  $("lbl-filter-changed").classList.toggle("hidden", res.mode !== "compare");
  $("btn-rerun-custom-m").classList.toggle("hidden", !allowEditM);

  const onlyChanged = res.mode === "compare" && $("chk-filter-changed").checked;
  const selectedCluster = filterCluster.value;

  // Build header
  let hdr = `<tr><th>#</th><th>Tọa độ X<sub>i</sub></th>`;
  if (res.mcfcm) hdr += `<th>δ<sub>i</sub>*</th><th>Hệ số m<sub>i</sub></th>`;
  else hdr += `<th>Hệ số m</th>`;

  for (let k = 0; k < res.n_clusters; k++) {
    hdr += `<th>U(i, C${k + 1})</th>`;
  }
  if (res.mode === "compare") {
    hdr += `<th>Cụm FCM</th><th>Cụm MC-FCM</th>`;
  } else {
    hdr += `<th>Cụm</th>`;
  }
  if (res.has_labels) hdr += `<th>Nhãn gốc</th>`;
  hdr += `</tr>`;
  thead.innerHTML = hdr;

  tbody.innerHTML = "";
  const X = state.currentDataset.X;
  let shownCount = 0;
  const maxRows = 300;

  for (let i = 0; i < res.n_samples; i++) {
    const pCluster = primaryRun.labels[i];
    if (selectedCluster !== "all" && String(pCluster) !== selectedCluster) continue;
    if (onlyChanged && !changedSet.has(i)) continue;
    if (shownCount >= maxRows) break;
    shownCount++;

    const tr = document.createElement("tr");
    if (changedSet.has(i)) tr.classList.add("row-changed");

    const coordPreview = X[i].slice(0, 3).map((v) => Number(v).toFixed(2)).join(", ") + (X[i].length > 3 ? ", …" : "");
    let html = `<td>${i + 1}</td><td>[${coordPreview}]</td>`;

    if (res.mcfcm) {
      const dsVal = res.mcfcm.delta_star ? res.mcfcm.delta_star[i].toFixed(3) : "—";
      const mVal = state.customM ? state.customM[i] : res.mcfcm.m_values[i];
      if (allowEditM) {
        html += `<td>${dsVal}</td><td><input type="number" class="m-edit-input" data-idx="${i}" min="1.05" max="20" step="0.1" value="${mVal.toFixed(3)}" /></td>`;
      } else {
        html += `<td>${dsVal}</td><td><strong>${mVal.toFixed(3)}</strong></td>`;
      }
    } else {
      html += `<td>${res.fcm.m_values[i].toFixed(2)}</td>`;
    }

    for (let k = 0; k < res.n_clusters; k++) {
      const uVal = primaryRun.membership[i][k];
      const color = CLUSTER_COLORS[k % CLUSTER_COLORS.length];
      html += `<td>
        <div class="mem-bar-wrap">
          <div class="mem-bar"><div class="mem-bar-fill" style="width:${(uVal * 100).toFixed(0)}%;background:${color}"></div></div>
          <span>${uVal.toFixed(3)}</span>
        </div>
      </td>`;
    }

    if (res.mode === "compare") {
      const fC = res.fcm.labels[i];
      const mC = res.mcfcm.labels[i];
      const mMapped = res.comparison.mcfcm_to_fcm_map[mC] ?? mC;
      html += `<td><span class="cluster-chip" style="background:${CLUSTER_COLORS[fC % CLUSTER_COLORS.length]}">C${fC + 1}</span></td>`;
      html += `<td><span class="cluster-chip" style="background:${CLUSTER_COLORS[mMapped % CLUSTER_COLORS.length]}">C${mMapped + 1}</span></td>`;
    } else {
      html += `<td><span class="cluster-chip" style="background:${CLUSTER_COLORS[pCluster % CLUSTER_COLORS.length]}">C${pCluster + 1}</span></td>`;
    }

    if (res.has_labels) {
      html += `<td>Lớp ${res.true_labels[i] + 1}</td>`;
    }
    tr.innerHTML = html;
    tbody.appendChild(tr);
  }

  $("table-footer").textContent =
    shownCount < res.n_samples
      ? `Đang hiển thị ${shownCount}/${res.n_samples} dòng (dùng bộ lọc hoặc Xuất CSV để xem toàn bộ).`
      : `Hiển thị toàn bộ ${shownCount} phần tử.`;
}

// --- Export CSV ---
function exportResultsCSV() {
  const res = state.lastResult;
  if (!res) return;
  const primary = res.mcfcm || res.fcm;
  const X = state.currentDataset.X;
  const headers = ["Index", ...state.currentDataset.featureNames];
  if (res.mcfcm) headers.push("delta_star", "m_i");
  else headers.push("m");
  for (let k = 0; k < res.n_clusters; k++) headers.push(`U_C${k + 1}`);
  if (res.fcm) headers.push("Cluster_FCM");
  if (res.mcfcm) headers.push("Cluster_MCFCM");
  if (res.has_labels) headers.push("True_Label");

  const lines = [headers.join(",")];
  for (let i = 0; i < res.n_samples; i++) {
    const row = [i + 1, ...X[i]];
    if (res.mcfcm) row.push(res.mcfcm.delta_star ? res.mcfcm.delta_star[i] : "", res.mcfcm.m_values[i]);
    else row.push(res.fcm.m_values[i]);
    for (let k = 0; k < res.n_clusters; k++) row.push(primary.membership[i][k]);
    if (res.fcm) row.push(res.fcm.labels[i] + 1);
    if (res.mcfcm) row.push(res.mcfcm.labels[i] + 1);
    if (res.has_labels) row.push(res.true_labels[i] + 1);
    lines.push(row.join(","));
  }

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `mcfcm_results_${state.currentDataset.id || "data"}.csv`;
  a.click();
}

// --- Hover Tooltip & Click-to-Add on Scatter Canvas ---
function attachCanvasInteractions(canvasId, tooltipId) {
  const canvas = $(canvasId);
  const tooltip = $(tooltipId);

  canvas.addEventListener("mousemove", (e) => {
    const tf = state.canvasTransforms[canvasId];
    if (!tf) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;

    let bestIdx = -1;
    let bestDist = 14;
    tf.points2d.forEach((pt, i) => {
      const d = Math.hypot(tf.toPx(pt[0]) - mx, tf.toPy(pt[1]) - my);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    });

    if (bestIdx === -1) {
      tooltip.classList.add("hidden");
      return;
    }

    const uRow = tf.runData.membership[bestIdx].map((v, k) => `C${k + 1}: ${(v * 100).toFixed(1)}%`).join(" | ");
    const mVal = tf.runData.m_values[bestIdx];
    const dsVal = tf.runData.delta_star ? `<br/>δ<sub>i</sub>* = ${tf.runData.delta_star[bestIdx].toFixed(3)}` : "";
    tooltip.innerHTML = `
      <strong>Điểm #${bestIdx + 1}</strong> (Cụm ${tf.runData.labels[bestIdx] + 1})<br/>
      m<sub>i</sub> = <strong>${mVal.toFixed(3)}</strong>${dsVal}<br/>
      U: ${uRow}
    `;
    tooltip.style.left = `${Math.min(rect.width - 200, Math.max(8, e.clientX - rect.left + 12))}px`;
    tooltip.style.top = `${Math.max(8, e.clientY - rect.top - 10)}px`;
    tooltip.classList.remove("hidden");
  });

  canvas.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));

  // Click to add 2D point when Manual tab is active
  canvas.addEventListener("click", (e) => {
    const isManualTab = $("panel-manual").classList.contains("active");
    if (!isManualTab || !$("chk-canvas-draw").checked) return;
    const tf = state.canvasTransforms[canvasId];
    if (!tf) return;
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const my = (e.clientY - rect.top) * (canvas.height / rect.height);
    const xVal = Number(tf.fromPx(mx).toFixed(2));
    const yVal = Number(tf.fromPy(my).toFixed(2));
    state.manualRows.push([xVal, yVal, ""]);
    renderManualTable();
    applyManualData();
    runClustering();
  });
}

// --- Event Bindings ---
function bindEvents() {
  // Data tabs
  document.querySelectorAll("#data-tabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#data-tabs .tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`panel-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Viz tabs
  document.querySelectorAll("#viz-tabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#viz-tabs .tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".viz-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`viz-${btn.dataset.viz}`).classList.add("active");
      $("scatter-options").classList.toggle("hidden", btn.dataset.viz !== "scatter");
    });
  });

  // Dataset select
  $("select-dataset").addEventListener("change", async (e) => {
    await loadBuiltin(e.target.value, true);
    await runClustering();
  });

  $("btn-apply-paper-params").addEventListener("click", () => {
    applyRecommendedParams();
    runClustering();
  });

  // Mode segmented
  document.querySelectorAll("#mode-segmented .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      updateModeUI();
      if (state.lastResult) runClustering();
    });
  });

  // Sliders & numeric sync
  $("range-c").addEventListener("input", (e) => setC(e.target.value));
  $("input-c").addEventListener("change", (e) => setC(e.target.value));
  $("range-m").addEventListener("input", (e) => { setM(e.target.value); renderFig1Curve(); });
  $("input-m").addEventListener("change", (e) => { setM(e.target.value); renderFig1Curve(); });
  $("range-alpha").addEventListener("input", (e) => setAlpha(e.target.value));
  $("input-alpha").addEventListener("change", (e) => setAlpha(e.target.value));
  $("input-ml").addEventListener("change", renderFig1Curve);
  $("input-mu").addEventListener("change", renderFig1Curve);

  // Run buttons
  $("btn-run").addEventListener("click", () => runClustering(false));
  $("btn-run-top").addEventListener("click", () => runClustering(false));
  $("btn-rerun-custom-m").addEventListener("click", () => runClustering(true));
  $("btn-export-csv").addEventListener("click", exportResultsCSV);

  // Scatter toggles
  $("chk-size-by-m").addEventListener("change", () => state.lastResult && renderScatterSection(state.lastResult));
  $("chk-highlight-changed").addEventListener("change", () => state.lastResult && renderScatterSection(state.lastResult));

  // Table filters & custom m editing
  $("filter-cluster").addEventListener("change", () => state.lastResult && renderResultsTable(state.lastResult));
  $("chk-filter-changed").addEventListener("change", () => state.lastResult && renderResultsTable(state.lastResult));
  $("chk-custom-m").addEventListener("change", () => state.lastResult && renderResultsTable(state.lastResult));
  $("results-table").addEventListener("input", (e) => {
    if (e.target.classList.contains("m-edit-input")) {
      const idx = parseInt(e.target.dataset.idx, 10);
      const val = parseFloat(e.target.value);
      if (state.customM && !isNaN(val) && val > 1.0) {
        state.customM[idx] = val;
      }
    }
  });

  // Upload handlers
  const dropzone = $("dropzone");
  const fileInput = $("file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files[0]) readUploadedFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) readUploadedFile(e.target.files[0]);
  });
  $("chk-has-header").addEventListener("change", parseUploadedFile);
  $("select-label-col").addEventListener("change", parseUploadedFile);

  // Manual table handlers
  $("manual-table").addEventListener("input", (e) => {
    const r = e.target.dataset.r;
    const c = e.target.dataset.c;
    if (r !== undefined && c !== undefined) {
      state.manualRows[r][c] = c === "2" ? e.target.value : parseFloat(e.target.value);
    }
  });
  $("manual-table").addEventListener("click", (e) => {
    if (e.target.dataset.del !== undefined) {
      state.manualRows.splice(parseInt(e.target.dataset.del, 10), 1);
      renderManualTable();
    }
  });
  $("btn-manual-add-row").addEventListener("click", () => {
    state.manualRows.push([0, 0, ""]);
    renderManualTable();
  });
  $("btn-manual-clear").addEventListener("click", () => {
    state.manualRows = [];
    renderManualTable();
  });
  $("btn-manual-sample").addEventListener("click", () => {
    state.manualRows = [
      [1.8, 2.2, 0], [2.1, 2.5, 0], [1.9, 2.7, 0], [2.3, 2.1, 0], [2.0, 2.4, 0],
      [5.8, 2.4, 1], [6.4, 3.0, 1], [6.1, 2.1, 1], [6.8, 2.9, 1], [5.5, 3.2, 1],
      [3.8, 6.0, 2], [4.2, 6.5, 2], [3.6, 6.7, 2], [4.5, 6.1, 2], [4.0, 5.8, 2],
      [4.0, 2.7, 0], [4.3, 3.1, 1], [8.5, 6.5, 2]
    ];
    renderManualTable();
    applyManualData();
    runClustering();
  });
  $("btn-apply-manual").addEventListener("click", () => {
    applyManualData();
    runClustering();
  });

  // Modal
  $("btn-theory").addEventListener("click", () => $("theory-modal").classList.remove("hidden"));
  $("btn-modal-close").addEventListener("click", () => $("theory-modal").classList.add("hidden"));
  $("modal-close-bg").addEventListener("click", () => $("theory-modal").classList.add("hidden"));

  // Canvas interactions
  attachCanvasInteractions("canvas-fcm", "tooltip-fcm");
  attachCanvasInteractions("canvas-mcfcm", "tooltip-mcfcm");
}

function readUploadedFile(file) {
  const reader = new FileReader();
  reader.onload = async (ev) => {
    state.uploadedRawText = ev.target.result;
    await parseUploadedFile();
    await runClustering();
  };
  reader.readAsText(file);
}

document.addEventListener("DOMContentLoaded", init);
