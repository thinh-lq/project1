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
  canvasTransforms: {},
  chartMeta: {},
  hoveredPointIdx: null,
  selectedCluster: null,
  scatterView: { zoom: 1, panX: 0, panY: 0 },
  chartHover: {}
};

// --- HiDPI & Chart Formatting Helpers ---
function setupHiDPICanvas(canvas, fallbackW = 560, fallbackH = 380) {
  const holder = canvas.parentElement;
  const W = (holder && holder.clientWidth > 20) ? holder.clientWidth : fallbackW;
  const H = (holder && holder.clientHeight > 20) ? holder.clientHeight : fallbackH;
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const targetW = Math.round(W * dpr);
  const targetH = Math.round(H * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W, H };
}

function niceTicks(min, max, count = 5) {
  if (!isFinite(min) || !isFinite(max)) return [0];
  if (Math.abs(max - min) < 1e-12) return [min];
  const rawStep = (max - min) / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let niceStep;
  if (norm <= 1.2) niceStep = 1 * mag;
  else if (norm <= 2.5) niceStep = 2 * mag;
  else if (norm <= 6) niceStep = 5 * mag;
  else niceStep = 10 * mag;

  const start = Math.ceil(min / niceStep - 1e-9) * niceStep;
  const ticks = [];
  for (let v = start; v <= max + niceStep * 1e-6; v += niceStep) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : v);
    if (ticks.length > 20) break;
  }
  return ticks.length >= 2 ? ticks : [min, (min + max) / 2, max];
}

function formatTick(v) {
  if (!isFinite(v)) return "";
  if (Math.abs(v) < 1e-12) return "0";
  const abs = Math.abs(v);
  if (abs >= 1e5 || (abs > 0 && abs < 1e-3)) return v.toExponential(1);
  if (abs >= 1000) return `${(v / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1).replace(/\.0$/, "");
  return v.toFixed(2).replace(/\.?0+$/, "");
}

function positionTooltip(tooltip, rect, clientX, clientY) {
  tooltip.classList.remove("hidden");
  const tw = tooltip.offsetWidth || 200;
  const th = tooltip.offsetHeight || 80;
  let left = clientX - rect.left + 14;
  let top = clientY - rect.top - 12;
  if (left + tw > rect.width - 8) left = clientX - rect.left - tw - 14;
  if (top + th > rect.height - 8) top = rect.height - th - 8;
  left = Math.max(8, left);
  top = Math.max(8, top);
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function downloadCanvasPNG(canvasId) {
  const canvas = $(canvasId);
  if (!canvas) return;
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = `mcfcm_${canvasId}_${state.currentDataset.id || "chart"}.png`;
  a.click();
}

function getActiveVizTab() {
  const active = document.querySelector("#viz-tabs .tab.active");
  return active ? active.dataset.viz : "scatter";
}

function redrawActiveViz() {
  const res = state.lastResult;
  if (!res) return;
  const tab = getActiveVizTab();
  if (tab === "scatter") {
    renderScatterSection(res);
  } else if (tab === "m-dist") {
    renderMDistribution(res);
    renderFig1Curve();
  } else if (tab === "convergence") {
    renderConvergenceCharts(res);
  }
}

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
    await loadBuiltin(res.datasets[0].id, true);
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
    hint.innerHTML = "Chạy thuật toán <strong>MC-FCM</strong>: mỗi phần tử X<sub>i</sub> có hệ số mờ hóa m<sub>i</sub> riêng dựa trên mật độ lân cận.";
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
    state.selectedCluster = null;
    state.hoveredPointIdx = null;
    state.scatterView = { zoom: 1, panX: 0, panY: 0 };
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

// --- Canvas Scatter Plot (HiDPI, Shared Bounds, Zoom/Pan, Linked Hover) ---
function computeScatterBounds(res) {
  const allX = res.points_2d.map((p) => p[0]);
  const allY = res.points_2d.map((p) => p[1]);
  if (res.fcm && res.fcm.centroids_2d) {
    res.fcm.centroids_2d.forEach((c) => { allX.push(c[0]); allY.push(c[1]); });
  }
  if (res.mcfcm && res.mcfcm.centroids_2d) {
    res.mcfcm.centroids_2d.forEach((c) => { allX.push(c[0]); allY.push(c[1]); });
  }
  let minX = Math.min(...allX), maxX = Math.max(...allX);
  let minY = Math.min(...allY), maxY = Math.max(...allY);
  if (maxX === minX) { minX -= 1; maxX += 1; }
  if (maxY === minY) { minY -= 1; maxY += 1; }
  const dx = (maxX - minX) * 0.1;
  const dy = (maxY - minY) * 0.1;
  return { minX: minX - dx, maxX: maxX + dx, minY: minY - dy, maxY: maxY + dy };
}

function getScatterAxisLabels(res) {
  if (res.n_features > 2 && res.pca_explained_variance) {
    const p1 = (res.pca_explained_variance[0] * 100).toFixed(1);
    const p2 = (res.pca_explained_variance[1] * 100).toFixed(1);
    return { xLabel: `PC1 (${p1}%)`, yLabel: `PC2 (${p2}%)` };
  }
  const fNames = state.currentDataset.featureNames || ["X1", "X2"];
  return { xLabel: fNames[0] || "X1", yLabel: fNames[1] || "X2" };
}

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
  const showHull = $("chk-show-hull").checked;
  const baseBounds = computeScatterBounds(res);
  const axisLabels = getScatterAxisLabels(res);

  if (res.mode === "compare") {
    container.classList.remove("single-col");
    wrapFcm.classList.remove("hidden");
    wrapMc.classList.remove("hidden");
    lblHighlight.classList.remove("hidden");

    $("title-fcm-meta").textContent = `m = ${res.fcm.m_values[0]} • ${res.fcm.iterations} vòng lặp`;
    $("title-mcfcm-meta").textContent = `m_i ∈ [${Math.min(...res.mcfcm.m_values).toFixed(2)}, ${Math.max(...res.mcfcm.m_values).toFixed(2)}] • ${res.mcfcm.iterations} vòng lặp`;

    drawScatter("canvas-fcm", res.points_2d, res.fcm, {
      colorMap: null,
      changedSet: highlightChanged ? changedSet : null,
      sizeByM: false,
      showHull,
      baseBounds,
      axisLabels,
      compareOtherRun: res.mcfcm,
      compareOtherMap: res.comparison.mcfcm_to_fcm_map
    });
    drawScatter("canvas-mcfcm", res.points_2d, res.mcfcm, {
      colorMap: res.comparison.mcfcm_to_fcm_map,
      changedSet: highlightChanged ? changedSet : null,
      sizeByM,
      showHull,
      baseBounds,
      axisLabels,
      prevCentroids2d: res.fcm.centroids_2d,
      compareOtherRun: res.fcm,
      compareOtherMap: null
    });
  } else if (res.mode === "fcm") {
    container.classList.add("single-col");
    wrapFcm.classList.remove("hidden");
    wrapMc.classList.add("hidden");
    lblHighlight.classList.add("hidden");
    $("title-fcm-meta").textContent = `m = ${res.fcm.m_values[0]} • ${res.fcm.iterations} vòng lặp`;
    drawScatter("canvas-fcm", res.points_2d, res.fcm, {
      colorMap: null,
      changedSet: null,
      sizeByM: false,
      showHull,
      baseBounds,
      axisLabels
    });
  } else {
    container.classList.add("single-col");
    wrapFcm.classList.add("hidden");
    wrapMc.classList.remove("hidden");
    lblHighlight.classList.add("hidden");
    $("title-mcfcm-meta").textContent = `m_i ∈ [${Math.min(...res.mcfcm.m_values).toFixed(2)}, ${Math.max(...res.mcfcm.m_values).toFixed(2)}] • ${res.mcfcm.iterations} vòng lặp`;
    drawScatter("canvas-mcfcm", res.points_2d, res.mcfcm, {
      colorMap: null,
      changedSet: null,
      sizeByM,
      showHull,
      baseBounds,
      axisLabels
    });
  }

  // Interactive Legend
  const legend = $("cluster-legend");
  legend.innerHTML = "";
  const primaryRun = res.mcfcm || res.fcm;
  for (let k = 0; k < res.n_clusters; k++) {
    const color = CLUSTER_COLORS[k % CLUSTER_COLORS.length];
    const item = document.createElement("button");
    item.type = "button";
    item.className = "legend-item legend-item-clickable";
    if (state.selectedCluster === k) item.classList.add("is-selected");
    else if (state.selectedCluster !== null) item.classList.add("is-dimmed");
    item.innerHTML = `<span class="legend-dot" style="background:${color}"></span>Cụm ${k + 1}`;
    item.addEventListener("click", () => {
      state.selectedCluster = state.selectedCluster === k ? null : k;
      renderScatterSection(res);
    });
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

  if (sizeByM && primaryRun && res.mode !== "fcm") {
    const szItem = document.createElement("span");
    szItem.className = "legend-item";
    szItem.innerHTML = `<span class="legend-size-sample"><span class="legend-size-sm"></span>→<span class="legend-size-lg"></span></span> m<sub>i</sub> nhỏ → lớn`;
    legend.appendChild(szItem);
  }
}

function computeConvexHull(pts) {
  if (pts.length < 3) return pts;
  const sorted = [...pts].sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function drawScatter(canvasId, points2d, runData, opts) {
  const {
    colorMap = null,
    changedSet = null,
    sizeByM = false,
    showHull = true,
    baseBounds,
    axisLabels = { xLabel: "X1", yLabel: "X2" },
    prevCentroids2d = null,
    compareOtherRun = null,
    compareOtherMap = null
  } = opts;

  const canvas = $(canvasId);
  const { ctx, W, H } = setupHiDPICanvas(canvas, 560, 410);
  const padL = 56, padR = 20, padT = 18, padB = 46;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  // Apply zoom & pan around base bounds center
  const baseCx = (baseBounds.minX + baseBounds.maxX) / 2;
  const baseCy = (baseBounds.minY + baseBounds.maxY) / 2;
  const halfW = ((baseBounds.maxX - baseBounds.minX) / 2) / state.scatterView.zoom;
  const halfH = ((baseBounds.maxY - baseBounds.minY) / 2) / state.scatterView.zoom;
  const minX = baseCx - halfW + state.scatterView.panX;
  const maxX = baseCx + halfW + state.scatterView.panX;
  const minY = baseCy - halfH + state.scatterView.panY;
  const maxY = baseCy + halfH + state.scatterView.panY;

  const toPx = (x) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const toPy = (y) => padT + plotH - ((y - minY) / (maxY - minY)) * plotH;
  const fromPx = (px) => minX + ((px - padL) / plotW) * (maxX - minX);
  const fromPy = (py) => minY + ((padT + plotH - py) / plotH) * (maxY - minY);

  state.canvasTransforms[canvasId] = {
    W, H, padL, padR, padT, padB, plotW, plotH,
    minX, maxX, minY, maxY, baseBounds,
    toPx, toPy, fromPx, fromPy,
    points2d, runData, colorMap, compareOtherRun, compareOtherMap
  };

  // Nice gridlines & ticks
  const xTicks = niceTicks(minX, maxX, 5);
  const yTicks = niceTicks(minY, maxY, 5);

  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 1;
  xTicks.forEach((tx) => {
    const gx = toPx(tx);
    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke();
  });
  yTicks.forEach((ty) => {
    const gy = toPy(ty);
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke();
  });

  // Plot border
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Tick labels
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  xTicks.forEach((tx) => {
    const gx = toPx(tx);
    ctx.beginPath(); ctx.moveTo(gx, padT + plotH); ctx.lineTo(gx, padT + plotH + 4); ctx.strokeStyle = "#94a3b8"; ctx.stroke();
    ctx.fillText(formatTick(tx), gx, padT + plotH + 16);
  });
  ctx.textAlign = "right";
  yTicks.forEach((ty) => {
    const gy = toPy(ty);
    ctx.beginPath(); ctx.moveTo(padL - 4, gy); ctx.lineTo(padL, gy); ctx.strokeStyle = "#94a3b8"; ctx.stroke();
    ctx.fillText(formatTick(ty), padL - 7, gy + 4);
  });

  // Axis titles
  ctx.fillStyle = "#475569";
  ctx.font = "600 11.5px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(axisLabels.xLabel, padL + plotW / 2, H - 8);
  ctx.save();
  ctx.translate(14, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(axisLabels.yLabel, 0, 0);
  ctx.restore();

  // Clip plot region for hulls, points & centroids
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();

  // Draw cluster boundary hulls (vòng bao cụm)
  if (showHull) {
    const groups = new Map();
    points2d.forEach((pt, i) => {
      const rawCluster = runData.labels[i];
      const colorIdx = colorMap ? (colorMap[rawCluster] ?? rawCluster) : rawCluster;
      if (!groups.has(colorIdx)) groups.set(colorIdx, []);
      groups.get(colorIdx).push([toPx(pt[0]), toPy(pt[1])]);
    });

    groups.forEach((clusterPts, colorIdx) => {
      if (clusterPts.length < 3) return;
      const hull = computeConvexHull(clusterPts);
      if (hull.length < 3) return;
      const color = CLUSTER_COLORS[colorIdx % CLUSTER_COLORS.length];
      const isDimmed = state.selectedCluster !== null && colorIdx !== state.selectedCluster;

      ctx.save();
      ctx.beginPath();
      hull.forEach(([hx, hy], idx) => (idx === 0 ? ctx.moveTo(hx, hy) : ctx.lineTo(hx, hy)));
      ctx.closePath();
      ctx.fillStyle = hexToRgba(color, isDimmed ? 0.03 : 0.12);
      ctx.fill();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = hexToRgba(color, isDimmed ? 0.16 : 0.62);
      ctx.lineWidth = isDimmed ? 1.0 : 1.6;
      ctx.stroke();
      ctx.restore();
    });
  }

  const mVals = runData.m_values;
  const minM = Math.min(...mVals);
  const maxM = Math.max(...mVals);
  const baseRadius = points2d.length > 350 ? 3.5 : (points2d.length > 150 ? 4.2 : 4.8);

  // Draw data points
  points2d.forEach((pt, i) => {
    const px = toPx(pt[0]);
    const py = toPy(pt[1]);
    if (px < padL - 15 || px > padL + plotW + 15 || py < padT - 15 || py > padT + plotH + 15) return;

    const rawCluster = runData.labels[i];
    const colorIdx = colorMap ? (colorMap[rawCluster] ?? rawCluster) : rawCluster;
    const color = CLUSTER_COLORS[colorIdx % CLUSTER_COLORS.length];
    const isDimmed = state.selectedCluster !== null && colorIdx !== state.selectedCluster;

    let r = baseRadius;
    if (sizeByM && maxM > minM) {
      r = (baseRadius - 1.1) + ((mVals[i] - minM) / (maxM - minM)) * 5.6;
    }

    if (changedSet && changedSet.has(i) && !isDimmed) {
      ctx.beginPath();
      ctx.arc(px, py, r + 4.0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(250, 204, 21, 0.55)";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#0f172a";
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = isDimmed ? 0.14 : 0.88;
    ctx.fill();
    ctx.globalAlpha = isDimmed ? 0.18 : 0.95;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.globalAlpha = 1.0;
  });

  // Optional dashed displacement vector from FCM centroids -> MC-FCM centroids
  if (prevCentroids2d && colorMap) {
    runData.centroids_2d.forEach((c, k) => {
      const mappedIdx = colorMap[k] ?? k;
      const oldC = prevCentroids2d[mappedIdx];
      if (!oldC) return;
      const x1 = toPx(oldC[0]), y1 = toPy(oldC[1]);
      const x2 = toPx(c[0]), y2 = toPy(c[1]);
      if (Math.hypot(x2 - x1, y2 - y1) < 3) return;
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.45)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x1, y1, 3, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(15, 23, 42, 0.45)";
      ctx.fill();
      ctx.restore();
    });
  }

  // Linked hover highlight ring
  if (state.hoveredPointIdx !== null && points2d[state.hoveredPointIdx]) {
    const hi = state.hoveredPointIdx;
    const hx = toPx(points2d[hi][0]);
    const hy = toPy(points2d[hi][1]);
    ctx.save();
    ctx.beginPath();
    ctx.arc(hx, hy, 10, 0, Math.PI * 2);
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(hx, hy, 13, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(37, 99, 235, 0.45)";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  // Draw centroids as stars + crisp V_k badge
  runData.centroids_2d.forEach((c, k) => {
    const px = toPx(c[0]);
    const py = toPy(c[1]);
    const colorIdx = colorMap ? (colorMap[k] ?? k) : k;
    const color = CLUSTER_COLORS[colorIdx % CLUSTER_COLORS.length];
    const isDimmed = state.selectedCluster !== null && colorIdx !== state.selectedCluster;
    ctx.save();
    ctx.globalAlpha = isDimmed ? 0.25 : 1.0;
    drawStar(ctx, px, py, 5, 10.5, 4.8, color, "#0f172a");

    const label = `V${colorIdx + 1}`;
    ctx.font = "700 10.5px Segoe UI, system-ui, sans-serif";
    const tw = ctx.measureText(label).width;
    const bx = Math.min(padL + plotW - tw - 12, px + 9);
    const by = Math.max(padT + 4, py - 15);
    ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(bx, by, tw + 8, 15, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    ctx.textAlign = "left";
    ctx.fillText(label, bx + 4, by + 11);
    ctx.restore();
  });

  ctx.restore();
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
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = stroke;
  ctx.stroke();
}

// --- Chart: m_i Distribution (Eq. 4) with Theoretical Curve & Tooltip ---
function renderMDistribution(res) {
  const canvas = $("canvas-m-dist");
  const { ctx, W, H } = setupHiDPICanvas(canvas, 560, 360);
  const padL = 56, padR = 20, padT = 22, padB = 46;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const mc = res.mcfcm;
  if (!mc || !mc.delta_star) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Chọn chế độ MC-FCM hoặc So sánh để xem phân bố m_i.", W / 2, H / 2);
    $("m-stats-meta").textContent = "";
    state.chartMeta["canvas-m-dist"] = null;
    return;
  }

  const deltas = mc.delta_star;
  const ms = mc.m_values;
  const colorMap = res.comparison ? res.comparison.mcfcm_to_fcm_map : null;
  const minD = Math.min(...deltas), maxD = Math.max(...deltas);
  const minM = Math.min(...ms), maxM = Math.max(...ms);
  const meanM = ms.reduce((a, b) => a + b, 0) / ms.length;
  $("m-stats-meta").textContent = `min=${minM.toFixed(2)}, mean=${meanM.toFixed(2)}, max=${maxM.toFixed(2)}`;

  const padD = (maxD - minD) * 0.08 || 1;
  const padM = (maxM - minM) * 0.12 || 0.5;
  const x0 = Math.max(0, minD - padD), x1 = maxD + padD;
  const y0 = Math.max(1.0, minM - padM), y1 = maxM + padM;

  const toX = (v) => padL + ((v - x0) / (x1 - x0)) * plotW;
  const toY = (v) => padT + plotH - ((v - y0) / (y1 - y0)) * plotH;

  const xTicks = niceTicks(x0, x1, 5);
  const yTicks = niceTicks(y0, y1, 5);

  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 1;
  xTicks.forEach((tx) => { const gx = toX(tx); ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke(); });
  yTicks.forEach((ty) => { const gy = toY(ty); ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke(); });

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Tick labels
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  xTicks.forEach((tx) => ctx.fillText(formatTick(tx), toX(tx), padT + plotH + 16));
  ctx.textAlign = "right";
  yTicks.forEach((ty) => ctx.fillText(formatTick(ty), padL - 7, toY(ty) + 4));

  // Axis titles
  ctx.fillStyle = "#475569";
  ctx.font = "600 11.5px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Tổng khoảng cách lân cận δ_i* (Mật độ cao → thấp)", padL + plotW / 2, H - 8);
  ctx.save();
  ctx.translate(14, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Hệ số mờ hóa m_i", 0, 0);
  ctx.restore();

  // Mean m_i dashed reference line
  const meanY = toY(meanM);
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "rgba(124, 58, 237, 0.5)";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(padL, meanY);
  ctx.lineTo(padL + plotW, meanY);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#7c3aed";
  ctx.font = "600 10.5px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(`mean = ${meanM.toFixed(2)}`, padL + plotW - 6, meanY - 5);
  ctx.restore();

  // Theoretical Formula 4 curve
  const mL = parseFloat($("input-ml").value) || minM;
  const mU = parseFloat($("input-mu").value) || maxM;
  const alpha = parseFloat($("input-alpha").value) || 1.0;
  if (maxD > minD) {
    ctx.save();
    ctx.beginPath();
    ctx.strokeStyle = "rgba(37, 99, 235, 0.35)";
    ctx.lineWidth = 2.4;
    for (let s = 0; s <= 120; s++) {
      const t = s / 120;
      const d = minD + t * (maxD - minD);
      const mTheory = mL + (mU - mL) * Math.pow(t, alpha);
      const px = toX(d), py = toY(mTheory);
      if (s === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Scatter points
  const hoverIdx = state.chartHover["canvas-m-dist"];
  deltas.forEach((d, i) => {
    const rawC = mc.labels[i];
    const cIdx = colorMap ? (colorMap[rawC] ?? rawC) : rawC;
    const color = CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length];
    const px = toX(d), py = toY(ms[i]);
    ctx.beginPath();
    ctx.arc(px, py, hoverIdx === i ? 6.2 : 4.0, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = hoverIdx === i ? 1.0 : 0.82;
    ctx.fill();
    ctx.lineWidth = hoverIdx === i ? 2 : 0.8;
    ctx.strokeStyle = hoverIdx === i ? "#0f172a" : "#ffffff";
    ctx.stroke();
    ctx.globalAlpha = 1.0;
  });

  state.chartMeta["canvas-m-dist"] = { deltas, ms, labels: mc.labels, colorMap, toX, toY };
}

// --- Chart: Paper Figure 1 (Membership U vs Relative Distance for different m) ---
function renderFig1Curve() {
  const canvas = $("canvas-fig1");
  const { ctx, W, H } = setupHiDPICanvas(canvas, 560, 360);
  const padL = 56, padR = 20, padT = 22, padB = 46;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const toX = (r) => padL + r * plotW;
  const toY = (u) => padT + plotH - u * plotH;

  // Grid & ticks
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 1;
  ticks.forEach((t) => {
    const gx = toX(t), gy = toY(t);
    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke();
  });

  // Reference dashed crosshair at (0.5, 0.5)
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#cbd5e1";
  ctx.beginPath(); ctx.moveTo(toX(0.5), padT); ctx.lineTo(toX(0.5), padT + plotH); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(padL, toY(0.5)); ctx.lineTo(padL + plotW, toY(0.5)); ctx.stroke();
  ctx.restore();

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(padL, padT, plotW, plotH);

  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  ticks.forEach((t) => ctx.fillText(t.toFixed(2).replace(/\.00$/, ""), toX(t), padT + plotH + 16));
  ctx.textAlign = "right";
  ticks.forEach((t) => ctx.fillText(t.toFixed(2).replace(/\.00$/, ""), padL - 7, toY(t) + 4));

  const mL = Math.max(1.02, parseFloat($("input-ml").value) || 1.2);
  const mFixed = Math.max(1.02, parseFloat($("input-m").value) || 2.0);
  const mU = Math.max(1.02, parseFloat($("input-mu").value) || 5.0);
  const curves = [
    { m: mL, label: `m_L = ${mL}`, color: "#059669" },
    { m: mFixed, label: `m = ${mFixed}`, color: "#2563eb" },
    { m: mU, label: `m_U = ${mU}`, color: "#e11d48" }
  ];

  const evalU = (r, m) => {
    if (r <= 1e-6) return 1.0;
    if (r >= 1 - 1e-6) return 0.0;
    return 1.0 / (1.0 + Math.pow(r / (1.0 - r), 2.0 / (m - 1.0)));
  };

  curves.forEach(({ m, color }) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    for (let s = 0; s <= 200; s++) {
      const r = s / 200;
      const px = toX(r), py = toY(evalU(r, m));
      if (s === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  });

  // Legend box
  const legW = 114, legH = curves.length * 19 + 10;
  const legX = padL + plotW - legW - 10, legY = padT + 10;
  ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(legX, legY, legW, legH, 6);
  ctx.fill();
  ctx.stroke();
  curves.forEach(({ label, color }, idx) => {
    ctx.fillStyle = color;
    ctx.fillRect(legX + 10, legY + 12 + idx * 19, 14, 3);
    ctx.fillStyle = "#0f172a";
    ctx.font = "600 11px Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(label, legX + 30, legY + 17 + idx * 19);
  });

  // Hover vertical crosshair
  const hoverR = state.chartHover["canvas-fig1"];
  if (typeof hoverR === "number" && hoverR >= 0 && hoverR <= 1) {
    const hx = toX(hoverR);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + plotH); ctx.stroke();
    ctx.setLineDash([]);
    curves.forEach(({ m, color }) => {
      const hy = toY(evalU(hoverR, m));
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    });
    ctx.restore();
  }

  // Axis titles
  ctx.fillStyle = "#475569";
  ctx.font = "600 11.5px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Khoảng cách tương đối d₁ / (d₁ + d₂)", padL + plotW / 2, H - 8);
  ctx.save();
  ctx.translate(14, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Độ thuộc U(i, 1)", 0, 0);
  ctx.restore();

  state.chartMeta["canvas-fig1"] = { padL, plotW, curves, evalU };
}

// --- Charts: Convergence with Gridlines, Epsilon Line & Hover Crosshair ---
function renderConvergenceCharts(res) {
  const seriesObj = [];
  const seriesShift = [];
  if (res.fcm) {
    seriesObj.push({ label: "FCM", color: "#2563eb", data: res.fcm.objective_history });
    seriesShift.push({ label: "FCM", color: "#2563eb", data: res.fcm.shift_history.map((v) => Math.log10(Math.max(v, 1e-12))), raw: res.fcm.shift_history });
  }
  if (res.mcfcm) {
    seriesObj.push({ label: "MC-FCM", color: "#7c3aed", data: res.mcfcm.objective_history });
    seriesShift.push({ label: "MC-FCM", color: "#7c3aed", data: res.mcfcm.shift_history.map((v) => Math.log10(Math.max(v, 1e-12))), raw: res.mcfcm.shift_history });
  }
  const eps = Math.max(1e-12, parseFloat($("input-eps").value) || 1e-5);
  drawLineChart("canvas-obj", seriesObj, "Vòng lặp", "J(U, V)", null);
  drawLineChart("canvas-shift", seriesShift, "Vòng lặp", "log₁₀ ||ΔV||", {
    value: Math.log10(eps),
    label: `ε = ${eps.toExponential(0)}`
  });
}

function drawLineChart(canvasId, seriesList, xLabel, yLabel, refLine) {
  const canvas = $(canvasId);
  const { ctx, W, H } = setupHiDPICanvas(canvas, 560, 360);
  const padL = 62, padR = 20, padT = 22, padB = 46;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  if (!seriesList.length) {
    state.chartMeta[canvasId] = null;
    return;
  }

  const maxLen = Math.max(...seriesList.map((s) => s.data.length), 2);
  const allVals = seriesList.flatMap((s) => s.data);
  if (refLine && isFinite(refLine.value)) allVals.push(refLine.value);
  let minY = Math.min(...allVals), maxY = Math.max(...allVals);
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const dy = (maxY - minY) * 0.1;
  minY -= dy; maxY += dy;

  const toX = (i) => padL + (i / Math.max(1, maxLen - 1)) * plotW;
  const toY = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

  // Nice integer X ticks & Y ticks
  const rawXTicks = niceTicks(1, maxLen, 5);
  const xTicks = [...new Set(rawXTicks.map((v) => Math.max(1, Math.min(maxLen, Math.round(v)))))];
  const yTicks = niceTicks(minY, maxY, 5);

  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 1;
  xTicks.forEach((tx) => { const gx = toX(tx - 1); ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke(); });
  yTicks.forEach((ty) => { const gy = toY(ty); ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke(); });

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Reference threshold line (epsilon)
  if (refLine && isFinite(refLine.value)) {
    const ry = toY(refLine.value);
    if (ry >= padT && ry <= padT + plotH) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(220, 38, 38, 0.65)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(padL, ry); ctx.lineTo(padL + plotW, ry); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#dc2626";
      ctx.font = "600 10.5px Segoe UI, system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`Ngưỡng ${refLine.label}`, padL + plotW - 6, ry - 5);
      ctx.restore();
    }
  }

  // Lines & end markers
  seriesList.forEach((s) => {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.4;
    s.data.forEach((v, i) => {
      const px = toX(i), py = toY(v);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // End dot
    const lastIdx = s.data.length - 1;
    if (lastIdx >= 0) {
      ctx.beginPath();
      ctx.arc(toX(lastIdx), toY(s.data[lastIdx]), 4, 0, Math.PI * 2);
      ctx.fillStyle = s.color;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  });

  // Legend box
  const legW = 128, legH = seriesList.length * 19 + 10;
  const legX = padL + plotW - legW - 10, legY = padT + 10;
  ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(legX, legY, legW, legH, 6);
  ctx.fill();
  ctx.stroke();
  seriesList.forEach((s, idx) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(legX + 10, legY + 12 + idx * 19, 14, 3);
    ctx.fillStyle = "#0f172a";
    ctx.font = "600 11px Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`${s.label} (${s.data.length} vòng)`, legX + 30, legY + 17 + idx * 19);
  });

  // Hover crosshair
  const hoverIter = state.chartHover[canvasId];
  if (typeof hoverIter === "number" && hoverIter >= 0 && hoverIter < maxLen) {
    const hx = toX(hoverIter);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + plotH); ctx.stroke();
    ctx.setLineDash([]);
    seriesList.forEach((s) => {
      if (hoverIter < s.data.length) {
        const hy = toY(s.data[hoverIter]);
        ctx.beginPath();
        ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = s.color;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
      }
    });
    ctx.restore();
  }

  // Tick labels & axis titles
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  xTicks.forEach((tx) => ctx.fillText(String(tx), toX(tx - 1), padT + plotH + 16));
  ctx.textAlign = "right";
  yTicks.forEach((ty) => ctx.fillText(formatTick(ty), padL - 7, toY(ty) + 4));

  ctx.fillStyle = "#475569";
  ctx.font = "600 11.5px Segoe UI, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, padL + plotW / 2, H - 8);
  ctx.save();
  ctx.translate(14, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();

  state.chartMeta[canvasId] = { padL, plotW, maxLen, seriesList, yLabel };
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

// --- Hover Tooltip, Zoom/Pan, Linked Hover & Click-to-Add on Scatter Canvas ---
function attachCanvasInteractions(canvasId, tooltipId) {
  const canvas = $(canvasId);
  const tooltip = $(tooltipId);

  let isDragging = false;
  let movedEnough = false;
  let dragStartX = 0, dragStartY = 0;
  let panStartX = 0, panStartY = 0;

  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    const tf = state.canvasTransforms[canvasId];
    if (!tf) return;
    isDragging = true;
    movedEnough = false;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    panStartX = state.scatterView.panX;
    panStartY = state.scatterView.panY;
  });

  window.addEventListener("mouseup", () => {
    if (isDragging) {
      isDragging = false;
      canvas.classList.remove("is-panning");
    }
  });

  canvas.addEventListener("wheel", (e) => {
    const tf = state.canvasTransforms[canvasId];
    if (!tf || !state.lastResult) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const dataX = tf.fromPx(mx);
    const dataY = tf.fromPy(my);

    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    const nextZoom = Math.max(0.8, Math.min(20, state.scatterView.zoom * factor));
    const ratio = state.scatterView.zoom / nextZoom;
    const baseCx = (tf.baseBounds.minX + tf.baseBounds.maxX) / 2;
    const baseCy = (tf.baseBounds.minY + tf.baseBounds.maxY) / 2;

    state.scatterView.zoom = nextZoom;
    state.scatterView.panX = (dataX - baseCx) * (1 - ratio) + state.scatterView.panX * ratio;
    state.scatterView.panY = (dataY - baseCy) * (1 - ratio) + state.scatterView.panY * ratio;
    renderScatterSection(state.lastResult);
  }, { passive: false });

  canvas.addEventListener("mousemove", (e) => {
    const tf = state.canvasTransforms[canvasId];
    if (!tf || !state.lastResult) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (isDragging) {
      const dxPx = e.clientX - dragStartX;
      const dyPx = e.clientY - dragStartY;
      if (Math.hypot(dxPx, dyPx) > 4) {
        movedEnough = true;
        canvas.classList.add("is-panning");
        const dataPerPxX = (tf.maxX - tf.minX) / tf.plotW;
        const dataPerPxY = (tf.maxY - tf.minY) / tf.plotH;
        state.scatterView.panX = panStartX - dxPx * dataPerPxX;
        state.scatterView.panY = panStartY + dyPx * dataPerPxY;
        tooltip.classList.add("hidden");
        renderScatterSection(state.lastResult);
      }
      return;
    }

    let bestIdx = -1;
    let bestDist = 14;
    tf.points2d.forEach((pt, i) => {
      const d = Math.hypot(tf.toPx(pt[0]) - mx, tf.toPy(pt[1]) - my);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    });

    const prevHover = state.hoveredPointIdx;
    state.hoveredPointIdx = bestIdx === -1 ? null : bestIdx;
    if (prevHover !== state.hoveredPointIdx) {
      renderScatterSection(state.lastResult);
    }

    if (bestIdx === -1) {
      tooltip.classList.add("hidden");
      return;
    }

    const rawCluster = tf.runData.labels[bestIdx];
    const mappedCluster = tf.colorMap ? (tf.colorMap[rawCluster] ?? rawCluster) : rawCluster;
    const uRow = tf.runData.membership[bestIdx]
      .map((v, k) => {
        const mk = tf.colorMap ? (tf.colorMap[k] ?? k) : k;
        return { mk, v };
      })
      .sort((a, b) => a.mk - b.mk)
      .map((item) => `C${item.mk + 1}: ${(item.v * 100).toFixed(1)}%`)
      .join(" | ");

    const mVal = tf.runData.m_values[bestIdx];
    const dsVal = tf.runData.delta_star ? `<br/>δ<sub>i</sub>* = ${tf.runData.delta_star[bestIdx].toFixed(3)}` : "";
    let compareLine = "";
    if (tf.compareOtherRun) {
      const otherRaw = tf.compareOtherRun.labels[bestIdx];
      const otherMapped = tf.compareOtherMap ? (tf.compareOtherMap[otherRaw] ?? otherRaw) : otherRaw;
      if (otherMapped !== mappedCluster) {
        compareLine = `<br/><span style="color:#fde047">⚡ Đổi cụm: C${otherMapped + 1} ↔ C${mappedCluster + 1}</span>`;
      }
    }

    tooltip.innerHTML = `
      <strong>Điểm #${bestIdx + 1}</strong> (Cụm ${mappedCluster + 1})<br/>
      m<sub>i</sub> = <strong>${mVal.toFixed(3)}</strong>${dsVal}<br/>
      U: ${uRow}${compareLine}
    `;
    positionTooltip(tooltip, rect, e.clientX, e.clientY);
  });

  canvas.addEventListener("mouseleave", () => {
    tooltip.classList.add("hidden");
    if (state.hoveredPointIdx !== null && state.lastResult) {
      state.hoveredPointIdx = null;
      renderScatterSection(state.lastResult);
    }
  });

  // Click to add 2D point when Manual tab is active (ignore after drag-pan)
  canvas.addEventListener("click", (e) => {
    if (movedEnough) {
      movedEnough = false;
      return;
    }
    const isManualTab = $("panel-manual").classList.contains("active");
    if (!isManualTab || !$("chk-canvas-draw").checked) return;
    const tf = state.canvasTransforms[canvasId];
    if (!tf) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mx < tf.padL || mx > tf.padL + tf.plotW || my < tf.padT || my > tf.padT + tf.plotH) return;
    const xVal = Number(tf.fromPx(mx).toFixed(2));
    const yVal = Number(tf.fromPy(my).toFixed(2));
    state.manualRows.push([xVal, yVal, ""]);
    renderManualTable();
    applyManualData();
    runClustering();
  });
}

// --- Hover Tooltips for Secondary Charts (m_i, Fig 1, Convergence) ---
function attachSecondaryChartInteractions() {
  // 1. m_i Distribution hover
  const cMDist = $("canvas-m-dist");
  const tMDist = $("tooltip-m-dist");
  cMDist.addEventListener("mousemove", (e) => {
    const meta = state.chartMeta["canvas-m-dist"];
    if (!meta || !state.lastResult) return;
    const rect = cMDist.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = -1, bestD = 14;
    meta.deltas.forEach((d, i) => {
      const dist = Math.hypot(meta.toX(d) - mx, meta.toY(meta.ms[i]) - my);
      if (dist < bestD) { bestD = dist; best = i; }
    });
    if (state.chartHover["canvas-m-dist"] !== best) {
      state.chartHover["canvas-m-dist"] = best;
      renderMDistribution(state.lastResult);
    }
    if (best === -1) { tMDist.classList.add("hidden"); return; }
    const rawC = meta.labels[best];
    const cIdx = meta.colorMap ? (meta.colorMap[rawC] ?? rawC) : rawC;
    tMDist.innerHTML = `
      <strong>Điểm #${best + 1}</strong> (Cụm ${cIdx + 1})<br/>
      δ<sub>i</sub>* = <strong>${meta.deltas[best].toFixed(3)}</strong><br/>
      m<sub>i</sub> = <strong>${meta.ms[best].toFixed(3)}</strong>
    `;
    positionTooltip(tMDist, rect, e.clientX, e.clientY);
  });
  cMDist.addEventListener("mouseleave", () => {
    tMDist.classList.add("hidden");
    state.chartHover["canvas-m-dist"] = -1;
    if (state.lastResult) renderMDistribution(state.lastResult);
  });

  // 2. Paper Figure 1 hover
  const cFig1 = $("canvas-fig1");
  const tFig1 = $("tooltip-fig1");
  cFig1.addEventListener("mousemove", (e) => {
    const meta = state.chartMeta["canvas-fig1"];
    if (!meta) return;
    const rect = cFig1.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const r = (mx - meta.padL) / meta.plotW;
    if (r < 0 || r > 1) {
      tFig1.classList.add("hidden");
      state.chartHover["canvas-fig1"] = null;
      renderFig1Curve();
      return;
    }
    state.chartHover["canvas-fig1"] = r;
    renderFig1Curve();
    const lines = meta.curves.map((c) => `<span style="color:${c.color}">●</span> ${c.label}: <strong>${meta.evalU(r, c.m).toFixed(3)}</strong>`).join("<br/>");
    tFig1.innerHTML = `<strong>d₁/(d₁+d₂) = ${r.toFixed(2)}</strong><br/>${lines}`;
    positionTooltip(tFig1, rect, e.clientX, e.clientY);
  });
  cFig1.addEventListener("mouseleave", () => {
    tFig1.classList.add("hidden");
    state.chartHover["canvas-fig1"] = null;
    renderFig1Curve();
  });

  // 3. Convergence charts hover
  [
    { id: "canvas-obj", tip: "tooltip-obj", isShift: false },
    { id: "canvas-shift", tip: "tooltip-shift", isShift: true }
  ].forEach(({ id, tip, isShift }) => {
    const canvas = $(id);
    const tooltip = $(tip);
    canvas.addEventListener("mousemove", (e) => {
      const meta = state.chartMeta[id];
      if (!meta || !state.lastResult) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const ratio = (mx - meta.padL) / meta.plotW;
      if (ratio < -0.02 || ratio > 1.02) {
        tooltip.classList.add("hidden");
        state.chartHover[id] = null;
        renderConvergenceCharts(state.lastResult);
        return;
      }
      const iterIdx = Math.max(0, Math.min(meta.maxLen - 1, Math.round(ratio * (meta.maxLen - 1))));
      if (state.chartHover[id] !== iterIdx) {
        state.chartHover[id] = iterIdx;
        renderConvergenceCharts(state.lastResult);
      }
      const rows = meta.seriesList.map((s) => {
        if (iterIdx >= s.data.length) return `<span style="color:${s.color}">●</span> ${s.label}: <em>đã hội tụ</em>`;
        const val = isShift && s.raw ? s.raw[iterIdx].toExponential(2) : s.data[iterIdx].toFixed(4);
        return `<span style="color:${s.color}">●</span> ${s.label}: <strong>${val}</strong>`;
      }).join("<br/>");
      tooltip.innerHTML = `<strong>Vòng lặp ${iterIdx + 1}</strong><br/>${rows}`;
      positionTooltip(tooltip, rect, e.clientX, e.clientY);
    });
    canvas.addEventListener("mouseleave", () => {
      tooltip.classList.add("hidden");
      state.chartHover[id] = null;
      if (state.lastResult) renderConvergenceCharts(state.lastResult);
    });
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
      requestAnimationFrame(redrawActiveViz);
    });
  });

  // Chart toolbar actions (Reset Zoom & Save PNG)
  document.querySelectorAll("[data-reset-zoom]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scatterView = { zoom: 1, panX: 0, panY: 0 };
      if (state.lastResult) renderScatterSection(state.lastResult);
    });
  });
  document.querySelectorAll("[data-save-png]").forEach((btn) => {
    btn.addEventListener("click", () => downloadCanvasPNG(btn.dataset.savePng));
  });

  // Responsive HiDPI redraw on window resize
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(redrawActiveViz, 120);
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
  $("chk-show-hull").addEventListener("change", () => state.lastResult && renderScatterSection(state.lastResult));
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
  attachSecondaryChartInteractions();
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
