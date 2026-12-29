/* InsightSQL — Vanilla JS Client */

const els = {
  dataSourceRadios: document.querySelectorAll('input[name="data-source"]'),
  uploadPanel: document.getElementById("upload-panel"),
  csvFileInput: document.getElementById("csv-file-input"),
  fileLabelText: document.getElementById("file-label-text"),
  uploadBtn: document.getElementById("upload-btn"),
  activeDatasetName: document.getElementById("active-dataset-name"),
  headerDatasetBadge: document.getElementById("header-dataset-badge"),
  apiKeyInput: document.getElementById("api-key-input"),
  saveKeyBtn: document.getElementById("save-key-btn"),
  llmStatusPill: document.getElementById("llm-status-pill"),
  llmStatusText: document.getElementById("llm-status-text"),
  toast: document.getElementById("global-toast"),

  kpiRows: document.getElementById("kpi-rows"),
  kpiCols: document.getElementById("kpi-cols"),
  kpiChurn: document.getElementById("kpi-churn"),
  kpiMissing: document.getElementById("kpi-missing"),
  kpiDupes: document.getElementById("kpi-dupes"),

  previewTableWrap: document.getElementById("preview-table-wrap"),
  schemaTableWrap: document.getElementById("schema-table-wrap"),
  tabBtns: document.querySelectorAll(".tab-btn"),

  exampleChips: document.getElementById("example-chips"),
  analyzeForm: document.getElementById("analyze-form"),
  questionInput: document.getElementById("question-input"),
  analyzeBtn: document.getElementById("analyze-btn"),
  questionError: document.getElementById("question-error"),

  loadingCard: document.getElementById("loading-card"),
  resultsSection: document.getElementById("results-section"),

  stripValBadge: document.getElementById("strip-val-badge"),
  stripExecTime: document.getElementById("strip-exec-time"),
  stripRowCount: document.getElementById("strip-row-count"),
  stripAttempts: document.getElementById("strip-attempts"),

  resQuestion: document.getElementById("res-question"),
  resObjective: document.getElementById("res-objective"),
  resColumns: document.getElementById("res-columns"),
  resMetrics: document.getElementById("res-metrics"),
  resGroupings: document.getElementById("res-groupings"),
  resSteps: document.getElementById("res-steps"),
  resAssumptions: document.getElementById("res-assumptions"),
  resSql: document.getElementById("res-sql"),
  copySqlBtn: document.getElementById("copy-sql-btn"),
  resetSqlBtn: document.getElementById("reset-sql-btn"),
  runSqlBtn: document.getElementById("run-sql-btn"),
  sqlErrorBanner: document.getElementById("sql-error-banner"),
  exportCsvBtn: document.getElementById("export-csv-btn"),
  exportReportBtn: document.getElementById("export-report-btn"),
  simulatorCard: document.getElementById("simulator-card"),
  simSlider: document.getElementById("sim-slider"),
  simPctValue: document.getElementById("sim-pct-value"),
  simRetained: document.getElementById("sim-retained"),
  simMonthly: document.getElementById("sim-monthly"),
  simAnnual: document.getElementById("sim-annual"),
  simNote: document.getElementById("sim-note"),
  predictBtn: document.getElementById("predict-btn"),
  mlLoading: document.getElementById("ml-loading"),
  mlError: document.getElementById("ml-error"),
  mlResults: document.getElementById("ml-results"),
  mlAuc: document.getElementById("ml-auc"),
  mlAcc: document.getElementById("ml-acc"),
  mlPrec: document.getElementById("ml-prec"),
  mlRec: document.getElementById("ml-rec"),
  mlActiveTotal: document.getElementById("ml-active-total"),
  mlRiskHigh: document.getElementById("ml-risk-high"),
  mlRiskMed: document.getElementById("ml-risk-med"),
  mlRiskLow: document.getElementById("ml-risk-low"),
  mlDriversChart: document.getElementById("ml-drivers-chart"),
  mlRiskTableWrap: document.getElementById("ml-risk-table-wrap"),
  mlMetaNote: document.getElementById("ml-meta-note"),
  exportRiskCsvBtn: document.getElementById("export-risk-csv-btn"),
  resExecTime: document.getElementById("res-exec-time"),
  resAttempts: document.getElementById("res-attempts"),
  resTableWrap: document.getElementById("res-table-wrap"),
  resValBadge: document.getElementById("res-val-badge"),
  resValChecks: document.getElementById("res-val-checks"),
  resValWarnings: document.getElementById("res-val-warnings"),
  resValIssues: document.getElementById("res-val-issues"),
  resChart: document.getElementById("res-chart"),
  resChartEmpty: document.getElementById("res-chart-empty"),
  resFinding: document.getElementById("res-finding"),
  resInterpretation: document.getElementById("res-interpretation"),
  recFinding: document.getElementById("rec-finding"),
  recImpact: document.getElementById("rec-impact"),
  recAction: document.getElementById("rec-action"),
  recCaveats: document.getElementById("rec-caveats"),
};

let toastTimer = null;
let originalSql = "";
let lastResultData = null;
let currentRevenueContext = null;
let lastAtRiskData = null;

function formatCurrency(val) {
  return Number(val || 0).toLocaleString(undefined, {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  });
}

function updateSimulator() {
  if (!currentRevenueContext) {
    els.simulatorCard.classList.add("hidden");
    return;
  }
  const pct = Number(els.simSlider.value || 5);
  const ratio = pct / 100;
  const retained = Math.round(currentRevenueContext.churned_customers * ratio);
  const monthlySaved = currentRevenueContext.monthly_revenue_at_risk * ratio;
  const annualSaved = monthlySaved * 12;

  els.simPctValue.textContent = String(pct);
  els.simRetained.textContent = retained.toLocaleString();
  els.simMonthly.textContent = formatCurrency(monthlySaved);
  els.simAnnual.textContent = formatCurrency(annualSaved);
  els.simNote.textContent = `Based on ${currentRevenueContext.churned_customers.toLocaleString()} churned customers representing ${formatCurrency(currentRevenueContext.monthly_revenue_at_risk)}/month in at-risk ${currentRevenueContext.charge_column} revenue.`;
  els.simulatorCard.classList.remove("hidden");
}

function renderChart(chart) {
  if (chart && window.Plotly) {
    els.resChartEmpty.classList.add("hidden");
    els.resChart.classList.remove("hidden");
    const layout = {
      ...(chart.layout || {}),
      autosize: true,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#f7f9fc",
      font: {
        ...(chart.layout?.font || {}),
        family: "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        color: "#0a2540",
      },
    };
    window.Plotly.newPlot(els.resChart, chart.data || [], layout, {
      responsive: true,
      displaylogo: false,
    });
  } else {
    els.resChart.replaceChildren();
    els.resChart.classList.add("hidden");
    els.resChartEmpty.classList.remove("hidden");
  }
}

function renderValidation(val) {
  const valStatus = (val.status || "FAIL").toUpperCase();
  applyValidationBadge(els.stripValBadge, valStatus, true);
  applyValidationBadge(els.resValBadge, valStatus, false);
  els.resValChecks.replaceChildren();
  (val.checks_performed || []).forEach((chk) => {
    const li = document.createElement("li");
    const icon = chk.status === "PASS" ? "✅" : chk.status === "WARN" ? "⚠️" : "❌";
    const strong = document.createElement("strong");
    strong.textContent = `${icon} ${chk.name}: `;
    li.appendChild(strong);
    li.appendChild(document.createTextNode(chk.details || ""));
    els.resValChecks.appendChild(li);
  });

  if (val.warnings && val.warnings.length > 0) {
    els.resValWarnings.textContent = val.warnings.join("\n");
    els.resValWarnings.classList.remove("hidden");
  } else {
    els.resValWarnings.classList.add("hidden");
  }

  if (val.issues && val.issues.length > 0) {
    els.resValIssues.textContent = val.issues.join("\n");
    els.resValIssues.classList.remove("hidden");
  } else {
    els.resValIssues.classList.add("hidden");
  }
}

function exportTableAsCsv(dataObj, filename) {
  if (!dataObj || !dataObj.columns || dataObj.columns.length === 0) {
    showToast("No rows available to export.", true);
    return;
  }
  const escapeCell = (val) => {
    const s = val === null || val === undefined ? "" : String(val);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [
    dataObj.columns.map(escapeCell).join(","),
    ...(dataObj.rows || []).map((row) => row.map(escapeCell).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast(`Downloaded ${filename}`);
}

function downloadCsv() {
  exportTableAsCsv(lastResultData, "insightsql-result.csv");
}

async function runChurnPrediction() {
  els.predictBtn.disabled = true;
  els.mlLoading.classList.remove("hidden");
  els.mlError.classList.add("hidden");

  try {
    const res = await fetch("/api/predict", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Model training failed.");

    const m = data.metrics || {};
    els.mlAuc.textContent = Number(m.roc_auc || 0).toFixed(3);
    els.mlAcc.textContent = `${Number(m.accuracy_pct || 0).toFixed(1)}%`;
    els.mlPrec.textContent = `${Number(m.precision_pct || 0).toFixed(1)}%`;
    els.mlRec.textContent = `${Number(m.recall_pct || 0).toFixed(1)}%`;

    const r = data.risk_summary || {};
    els.mlActiveTotal.textContent = Number(r.active_customers || 0).toLocaleString();
    els.mlRiskHigh.textContent = Number(r.high_risk || 0).toLocaleString();
    els.mlRiskMed.textContent = Number(r.medium_risk || 0).toLocaleString();
    els.mlRiskLow.textContent = Number(r.low_risk || 0).toLocaleString();

    if (data.drivers_chart && window.Plotly) {
      const layout = { ...(data.drivers_chart.layout || {}), autosize: true };
      window.Plotly.newPlot(els.mlDriversChart, data.drivers_chart.data || [], layout, {
        responsive: true,
        displaylogo: false,
      });
    }

    lastAtRiskData = data.at_risk || { columns: [], rows: [] };
    renderDataTable(els.mlRiskTableWrap, lastAtRiskData.columns || [], lastAtRiskData.rows || []);
    els.mlMetaNote.textContent = `Model: ${data.model_name} · Trained on ${Number(m.train_rows || 0).toLocaleString()} rows, evaluated on ${Number(m.test_rows || 0).toLocaleString()} held-out rows across ${m.features_used || 0} features.`;

    els.mlResults.classList.remove("hidden");
    showToast(`Model trained — ROC-AUC ${Number(m.roc_auc || 0).toFixed(3)}`);
  } catch (err) {
    els.mlError.textContent = err.message || "Prediction error.";
    els.mlError.classList.remove("hidden");
    showToast("Could not train churn model.", true);
  } finally {
    els.mlLoading.classList.add("hidden");
    els.predictBtn.disabled = false;
  }
}

function showToast(message, isError = false) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden", "toast-error");
  if (isError) {
    els.toast.classList.add("toast-error");
  }
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.classList.add("hidden");
  }, 3500);
}

function updateLlmStatus(status) {
  if (!status) return;
  if (els.llmStatusText) {
    els.llmStatusText.textContent = status.mode;
  } else {
    els.llmStatusPill.textContent = status.mode;
  }
  els.llmStatusPill.classList.toggle("status-online", Boolean(status.active));
  els.llmStatusPill.classList.toggle("status-offline", !status.active);
}

function applyValidationBadge(el, status, compact = false) {
  el.className = "badge";
  if (status === "PASS") {
    el.classList.add("badge-pass");
    el.textContent = compact ? "✓ Verified" : "✓ VALIDATION PASSED (High Confidence)";
  } else if (status === "WARN") {
    el.classList.add("badge-warn");
    el.textContent = compact ? "⚠ Warning" : "⚠ VALIDATION WARNING (Inspect Notes)";
  } else {
    el.classList.add("badge-fail");
    el.textContent = compact ? "✕ Failed" : "✕ VALIDATION FAILED (Do Not Trust Output)";
  }
}

function renderDataTable(container, columns, rows) {
  container.replaceChildren();
  if (!columns || columns.length === 0 || !rows || rows.length === 0) {
    const empty = document.createElement("p");
    empty.className = "helper-text";
    empty.style.padding = "0.9rem";
    empty.textContent = "No data returned.";
    container.appendChild(empty);
    return;
  }

  const table = document.createElement("table");
  table.className = "data-table";

  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  columns.forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    headerRow.appendChild(th);
  });
  thead.appendChild(headerRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    row.forEach((cell) => {
      const td = document.createElement("td");
      if (typeof cell === "number") {
        td.className = "num";
        td.textContent = Number.isInteger(cell)
          ? cell.toLocaleString()
          : cell.toLocaleString(undefined, { maximumFractionDigits: 2 });
      } else if (cell === null || cell === undefined) {
        td.textContent = "—";
      } else {
        td.textContent = String(cell);
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  container.appendChild(table);
}

function renderTags(container, items) {
  container.replaceChildren();
  if (!items || items.length === 0) {
    const span = document.createElement("span");
    span.className = "helper-text";
    span.textContent = "None";
    container.appendChild(span);
    return;
  }
  items.forEach((item) => {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = item;
    container.appendChild(tag);
  });
}

function renderList(container, items) {
  container.replaceChildren();
  (items || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    container.appendChild(li);
  });
}

function renderDatasetOverview(data) {
  const name = data.dataset_name || "Unknown Dataset";
  els.activeDatasetName.textContent = name;
  if (els.headerDatasetBadge) {
    els.headerDatasetBadge.textContent = name;
  }

  const k = data.kpis || {};
  els.kpiRows.textContent = Number(k.total_rows || 0).toLocaleString();
  els.kpiCols.textContent = Number(k.total_columns || 0).toLocaleString();
  els.kpiChurn.textContent = `${Number(k.baseline_churn_rate_pct || 0).toFixed(1)}%`;
  els.kpiMissing.textContent = `${Number(k.missing_cells_pct || 0)}%`;
  els.kpiDupes.textContent = Number(k.duplicate_rows || 0).toLocaleString();

  renderDataTable(els.previewTableWrap, data.preview?.columns || [], data.preview?.rows || []);

  const schemaRows = (data.schema || []).map((s) => [
    s.column,
    s.dtype,
    s.unique_count,
    s.null_count,
    `${s.null_pct}%`,
    (s.sample_values || []).join(", "),
  ]);
  renderDataTable(
    els.schemaTableWrap,
    ["Column", "Type", "Unique", "Nulls", "Null %", "Sample Values"],
    schemaRows
  );

  if (els.exampleChips.childElementCount === 0 && Array.isArray(data.example_questions)) {
    data.example_questions.forEach((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.textContent = q;
      btn.addEventListener("click", () => {
        els.questionInput.value = q;
        runAnalysis(q);
      });
      els.exampleChips.appendChild(btn);
    });
  }

  updateLlmStatus(data.llm_status);
}

function renderResults(data) {
  const plan = data.plan || {};
  const exec = data.execution || {};
  const val = data.validation || {};
  const insight = data.insight || {};
  const rec = data.recommendation || {};

  lastResultData = data.result || { columns: [], rows: [] };
  currentRevenueContext = data.revenue_context || null;
  originalSql = exec.executed_code || "";

  // Top summary strip
  els.stripExecTime.textContent = `${exec.execution_time_ms ?? 0} ms`;
  els.stripRowCount.textContent = `${exec.row_count ?? (lastResultData.rows?.length || 0)}`;
  els.stripAttempts.textContent = `${exec.attempts ?? 1}`;

  // Visualization
  renderChart(data.chart);

  // Insight
  els.resFinding.textContent = insight.finding || "—";
  els.resInterpretation.textContent = insight.interpretation || "—";

  // Recommendation + Simulator
  els.recFinding.textContent = rec.finding || "—";
  els.recImpact.textContent = rec.business_impact || "—";
  els.recAction.textContent = rec.recommended_action || "—";
  els.recCaveats.textContent = rec.assumptions_and_caveats || "—";
  updateSimulator();

  // Interactive SQL Editor
  els.resSql.value = originalSql || "-- No SQL generated";
  els.sqlErrorBanner.classList.add("hidden");
  els.resExecTime.textContent = `${exec.execution_time_ms ?? 0} ms`;
  els.resAttempts.textContent = `${exec.attempts ?? 1}`;

  // Table
  renderDataTable(els.resTableWrap, lastResultData.columns || [], lastResultData.rows || []);

  // Validation details
  renderValidation(val);

  // Analysis plan
  els.resQuestion.textContent = plan.business_question || els.questionInput.value;
  els.resObjective.textContent = plan.objective || "—";
  renderTags(els.resColumns, plan.relevant_columns);
  renderTags(els.resMetrics, plan.metrics);
  renderTags(els.resGroupings, plan.required_groupings);
  renderList(els.resSteps, plan.analysis_steps);
  renderList(els.resAssumptions, plan.assumptions);

  updateLlmStatus(data.llm_status);

  // Re-trigger subtle fade-up animation
  els.resultsSection.classList.add("hidden");
  void els.resultsSection.offsetWidth;
  els.resultsSection.classList.remove("hidden");
}

async function runCustomSql() {
  const sql = (els.resSql.value || "").trim();
  if (!sql) {
    showToast("SQL editor is empty.", true);
    return;
  }

  els.runSqlBtn.disabled = true;
  els.sqlErrorBanner.classList.add("hidden");

  try {
    const res = await fetch("/api/sql/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql, question: els.questionInput.value.trim() }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "SQL execution failed.");

    lastResultData = data.result || { columns: [], rows: [] };
    const exec = data.execution || {};
    els.stripExecTime.textContent = `${exec.execution_time_ms ?? 0} ms`;
    els.stripRowCount.textContent = `${exec.row_count ?? 0}`;
    els.stripAttempts.textContent = "1";
    els.resExecTime.textContent = `${exec.execution_time_ms ?? 0} ms`;
    els.resAttempts.textContent = "1";

    renderDataTable(els.resTableWrap, lastResultData.columns || [], lastResultData.rows || []);
    renderValidation(data.validation || {});
    renderChart(data.chart);
    showToast(`Executed in ${exec.execution_time_ms ?? 0} ms (${exec.row_count ?? 0} rows).`);
  } catch (err) {
    els.sqlErrorBanner.textContent = err.message || "SQL execution error.";
    els.sqlErrorBanner.classList.remove("hidden");
    showToast("SQL error — check message below editor.", true);
  } finally {
    els.runSqlBtn.disabled = false;
  }
}

async function fetchDataset() {
  try {
    const res = await fetch("/api/dataset");
    if (!res.ok) throw new Error("Failed to load dataset.");
    const data = await res.json();
    renderDatasetOverview(data);
  } catch (err) {
    showToast(err.message || "Error loading dataset", true);
  }
}

async function runAnalysis(questionText) {
  const question = (questionText ?? els.questionInput.value).trim();
  if (!question) {
    els.questionError.textContent = "Please enter a business question about your dataset.";
    els.questionError.classList.remove("hidden");
    showToast("Please enter a business question.", true);
    return;
  }

  els.analyzeBtn.disabled = true;
  els.questionError.classList.add("hidden");
  els.loadingCard.classList.remove("hidden");

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Analysis failed.");
    renderResults(data);
  } catch (err) {
    els.questionError.textContent = err.message || "Invalid question.";
    els.questionError.classList.remove("hidden");
    showToast("Please ask a valid dataset question.", true);
  } finally {
    els.loadingCard.classList.add("hidden");
    els.analyzeBtn.disabled = false;
  }
}

// Event Listeners
els.dataSourceRadios.forEach((radio) => {
  radio.addEventListener("change", async (e) => {
    if (e.target.value === "upload") {
      els.uploadPanel.classList.remove("hidden");
    } else {
      els.uploadPanel.classList.add("hidden");
      try {
        const res = await fetch("/api/dataset/sample", { method: "POST" });
        const data = await res.json();
        renderDatasetOverview(data);
        showToast("Switched to sample telecom dataset.");
      } catch {
        showToast("Could not load sample dataset.", true);
      }
    }
  });
});

els.csvFileInput.addEventListener("change", () => {
  const file = els.csvFileInput.files?.[0];
  if (file) {
    els.fileLabelText.textContent = file.name;
    els.uploadBtn.disabled = false;
  } else {
    els.fileLabelText.textContent = "Select a .csv file";
    els.uploadBtn.disabled = true;
  }
});

els.uploadBtn.addEventListener("click", async () => {
  const file = els.csvFileInput.files?.[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  els.uploadBtn.disabled = true;
  try {
    const res = await fetch("/api/dataset/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed.");
    renderDatasetOverview(data);
    showToast(`Loaded ${file.name}`);
  } catch (err) {
    showToast(err.message || "Error uploading CSV", true);
  } finally {
    els.uploadBtn.disabled = false;
  }
});

els.saveKeyBtn.addEventListener("click", async () => {
  const apiKey = els.apiKeyInput.value.trim();
  try {
    const res = await fetch("/api/config/api-key", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: apiKey }),
    });
    const data = await res.json();
    updateLlmStatus(data.llm_status);
    showToast(apiKey ? "Gemini API key applied." : "Switched to Offline Mode.");
  } catch {
    showToast("Failed to update API key.", true);
  }
});

els.tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    els.tabBtns.forEach((b) => {
      const isActive = b === btn;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-selected", String(isActive));
    });
    document.getElementById("tab-preview").classList.toggle("active", target === "preview");
    document.getElementById("tab-schema").classList.toggle("active", target === "schema");
  });
});

els.analyzeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runAnalysis();
});

els.copySqlBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.resSql.value || "");
    const prev = els.copySqlBtn.textContent;
    els.copySqlBtn.textContent = "Copied!";
    showToast("SQL copied to clipboard.");
    setTimeout(() => {
      els.copySqlBtn.textContent = prev;
    }, 1500);
  } catch {
    showToast("Could not copy SQL.", true);
  }
});

els.resetSqlBtn.addEventListener("click", () => {
  els.resSql.value = originalSql;
  els.sqlErrorBanner.classList.add("hidden");
  showToast("SQL reset to original query.");
});

els.runSqlBtn.addEventListener("click", runCustomSql);

els.resSql.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runCustomSql();
  }
});

els.simSlider.addEventListener("input", updateSimulator);
els.exportCsvBtn.addEventListener("click", downloadCsv);
els.exportReportBtn.addEventListener("click", () => window.print());
els.predictBtn.addEventListener("click", runChurnPrediction);
els.exportRiskCsvBtn.addEventListener("click", () =>
  exportTableAsCsv(lastAtRiskData, "insightsql-at-risk-customers.csv")
);

// Initialize
fetchDataset();
