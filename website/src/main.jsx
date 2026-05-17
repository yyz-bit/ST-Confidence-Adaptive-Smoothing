import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import "./styles.css";

echarts.use([BarChart, GridComponent, MarkLineComponent, TooltipComponent, CanvasRenderer]);

const COLORS = ["#475569", "#0f766e", "#b271ef", "#d97706", "#2563eb", "#dc2626", "#16a34a", "#9333ea"];
const SAMPLE_KEY_ALIASES = new Set(["sample_id", "sampleid", "sample", "sample_name", "sample_name", "sample_id", "id", "slice", "section"]);
const LONG_METHOD_KEYS = new Set(["method", "model", "algorithm", "strategy"]);
const LONG_VALUE_KEYS = new Set(["refined_ari", "ari", "score", "value", "metric", "result"]);
const EXCLUDED_NUMERIC_KEYS = new Set([
  "delta",
  "delta_adaptive",
  "triggered",
  "base_stability",
  "baseline_stability",
  "adaptive_stability",
  "view_consistency",
  "stability",
  "consistency",
  "index",
  "k"
]);
const API_BASE = import.meta.env.VITE_API_BASE || "/api";
const ADMIN_TOKEN_STORAGE_KEY = "st_visual_admin_token";

function getStoredAdminToken() {
  try {
    return window.localStorage.getItem(ADMIN_TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

function setStoredAdminToken(value) {
  try {
    if (value) {
      window.localStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, value);
    } else {
      window.localStorage.removeItem(ADMIN_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage failures so the page can still be used normally.
  }
}

async function apiRequest(path, options = {}) {
  const adminToken = getStoredAdminToken();
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(adminToken ? { "X-Admin-Token": adminToken } : {}),
      ...(options.headers || {})
    }
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `API request failed: ${response.status}`);
  }
  return payload;
}

function canonicalName(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[()\[\]{}]/g, "")
    .replace(/[\s./-]+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_|_$/g, "");
}

function methodKeyFromLabel(label, index = 0) {
  const key = canonicalName(label).replace(/[^\w\u4e00-\u9fa5]/g, "_").replace(/_+/g, "_").replace(/^_|_$/g, "");
  return key || `method_${index + 1}`;
}

function methodLabelFromKey(key, originalLabel) {
  const canonical = canonicalName(originalLabel || key);
  if (canonical === "baseline" || canonical === "stagate_postsmooth" || canonical === "stagate_postsmooth") {
    return "STAGATE-PostSmooth";
  }
  if (canonical === "adaptive" || canonical === "adaptive_postsmooth" || canonical === "adaptive_postsmooth") {
    return "Adaptive PostSmooth";
  }
  if (canonical === "mv_gate" || canonical === "mvgate") return "MV-Gate";
  if (canonical === "trigger_mv" || canonical === "triggermv") return "Trigger-MV";
  return String(originalLabel || key).replace(/_/g, " ");
}

function parseNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatNumber(value, digits = 4) {
  const number = parseNumber(value);
  return number === null ? "-" : number.toFixed(digits);
}

function mean(rows, key) {
  const values = rows.map((row) => parseNumber(row[key])).filter((value) => value !== null);
  if (!values.length) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1];

    if (char === '"' && inQuotes && next === '"') {
      field += '"';
      i += 1;
      continue;
    }

    if (char === '"') {
      inQuotes = !inQuotes;
      continue;
    }

    if (char === "," && !inQuotes) {
      row.push(field.trim());
      field = "";
      continue;
    }

    if ((char === "\n" || char === "\r") && !inQuotes) {
      if (char === "\r" && next === "\n") i += 1;
      row.push(field.trim());
      field = "";
      if (row.some((cell) => cell !== "")) rows.push(row);
      row = [];
      continue;
    }

    field += char;
  }

  row.push(field.trim());
  if (row.some((cell) => cell !== "")) rows.push(row);
  return rows;
}

function csvToObjects(text) {
  const rows = parseCsv(text);
  if (rows.length < 2) throw new Error("CSV 至少需要表头和一行数据。");
  const headers = rows[0];
  return rows.slice(1).map((cells) => {
    const item = {};
    headers.forEach((header, index) => {
      item[header] = cells[index] ?? "";
    });
    return item;
  });
}

function findKey(row, matcher) {
  return Object.keys(row).find((key) => matcher(canonicalName(key)));
}

function getSampleId(row, index) {
  const sampleKey = findKey(row, (key) => SAMPLE_KEY_ALIASES.has(key));
  return String(sampleKey ? row[sampleKey] : index + 1);
}

function toWideRowsFromLongFormat(rows) {
  if (!rows.length) return null;
  const first = rows[0];
  const sampleKey = findKey(first, (key) => SAMPLE_KEY_ALIASES.has(key));
  const methodKey = findKey(first, (key) => LONG_METHOD_KEYS.has(key));
  const valueKey = findKey(first, (key) => LONG_VALUE_KEYS.has(key));
  if (!sampleKey || !methodKey || !valueKey) return null;

  const grouped = new Map();
  const methodLabels = new Map();
  rows.forEach((row, index) => {
    const sampleId = String(row[sampleKey] || index + 1);
    const label = String(row[methodKey] || `Method ${index + 1}`);
    const key = methodKeyFromLabel(label, methodLabels.size);
    methodLabels.set(key, label);
    if (!grouped.has(sampleId)) grouped.set(sampleId, { sample_id: sampleId });
    grouped.get(sampleId)[key] = parseNumber(row[valueKey]);
  });

  return {
    rows: Array.from(grouped.values()),
    methodHeaders: Array.from(methodLabels.entries()).map(([key, label], index) => ({ key, label, index }))
  };
}

function detectMethodHeaders(rows) {
  const allHeaders = Array.from(new Set(rows.flatMap((row) => Object.keys(row))));
  return allHeaders
    .filter((header) => {
      const canonical = canonicalName(header);
      if (SAMPLE_KEY_ALIASES.has(canonical) || EXCLUDED_NUMERIC_KEYS.has(canonical)) return false;
      if (canonical.includes("delta") || canonical.includes("stability") || canonical.includes("consistency")) return false;
      return rows.some((row) => parseNumber(row[header]) !== null);
    })
    .map((header, index) => ({
      key: methodKeyFromLabel(header, index),
      label: methodLabelFromKey(header, header),
      originalHeader: header,
      index
    }));
}

function finalizeDataset(rows, methodHeaders, sourceName) {
  if (!rows.length) throw new Error("没有识别到有效样本。");
  if (!methodHeaders.length) throw new Error("没有识别到数值型方法列。");

  const seenKeys = new Map();
  const methods = methodHeaders.map((method, index) => {
    let key = method.key;
    if (seenKeys.has(key)) key = `${key}_${seenKeys.get(key) + 1}`;
    seenKeys.set(method.key, (seenKeys.get(method.key) || 0) + 1);
    return {
      key,
      label: methodLabelFromKey(key, method.label || method.originalHeader),
      color: COLORS[index % COLORS.length],
      originalHeader: method.originalHeader || method.key
    };
  });

  const samples = rows.map((row, index) => {
    const sample = {
      sample_id: row.sample_id ? String(row.sample_id) : getSampleId(row, index),
      triggered: String(row.triggered).toLowerCase() === "true",
      case_type: row.case_type || ""
    };

    methods.forEach((method, methodIndex) => {
      const header = methodHeaders[methodIndex].originalHeader || methodHeaders[methodIndex].key;
      sample[method.key] = parseNumber(row[header] ?? row[methodHeaders[methodIndex].key]);
    });

    ["delta_adaptive", "base_stability", "adaptive_stability", "view_consistency"].forEach((key) => {
      if (row[key] !== undefined) sample[key] = parseNumber(row[key]);
    });

    return sample;
  });

  const baselineKey = findBaselineKey(methods);
  const adaptiveKey = findAdaptiveKey(methods);
  const triggerKey = methods.find((method) => canonicalName(method.key) === "trigger_mv" || canonicalName(method.label) === "trigger_mv")?.key || null;

  samples.forEach((sample) => {
    if (sample.delta_adaptive === undefined && baselineKey && adaptiveKey) {
      const baseline = parseNumber(sample[baselineKey]);
      const adaptive = parseNumber(sample[adaptiveKey]);
      if (baseline !== null && adaptive !== null) sample.delta_adaptive = adaptive - baseline;
    }
  });

  const methodMeans = Object.fromEntries(methods.map((method) => [method.key, mean(samples, method.key)]));
  const baselineMean = baselineKey ? methodMeans[baselineKey] : null;
  const adaptiveMean = adaptiveKey ? methodMeans[adaptiveKey] : null;
  const improvedCount = baselineKey && adaptiveKey
    ? samples.filter((sample) => parseNumber(sample[adaptiveKey]) > parseNumber(sample[baselineKey])).length
    : null;

  return {
    sourceName,
    samples,
    methods,
    baselineKey,
    adaptiveKey,
    triggerKey,
    summary: {
      sampleCount: samples.length,
      improvedCount,
      baselineMean,
      adaptiveMean,
      methodMeans
    }
  };
}

function normalizeRows(rows, sourceName) {
  const wide = toWideRowsFromLongFormat(rows);
  if (wide) return finalizeDataset(wide.rows, wide.methodHeaders, sourceName);

  const methodHeaders = detectMethodHeaders(rows);
  const normalizedRows = rows.map((row, index) => {
    const sample = { sample_id: getSampleId(row, index) };
    Object.keys(row).forEach((key) => {
      sample[key] = row[key];
    });
    return sample;
  });

  return finalizeDataset(normalizedRows, methodHeaders, sourceName);
}

function normalizeDataset(rawData, sourceName = "内置演示数据") {
  if (Array.isArray(rawData)) return normalizeRows(rawData, sourceName);
  if (rawData?.samples && Array.isArray(rawData.samples)) {
    const normalized = normalizeRows(rawData.samples, sourceName);
    return {
      ...normalized,
      breastCancer: rawData.breastCancer || null
    };
  }
  throw new Error("JSON 需要是数组，或包含 samples 数组。");
}

function normalizeFileText(text, fileName) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("文件内容为空。");
  if (fileName.toLowerCase().endsWith(".json") || trimmed.startsWith("{") || trimmed.startsWith("[")) {
    return normalizeDataset(JSON.parse(trimmed), fileName);
  }
  return normalizeRows(csvToObjects(trimmed), fileName);
}

function findBaselineKey(methods) {
  return methods.find((method) => {
    const key = canonicalName(method.key);
    const label = canonicalName(method.label);
    return key === "baseline" || label.includes("baseline") || label.includes("stagate_postsmooth") || label.includes("stagate_postsmooth");
  })?.key || methods[0]?.key || null;
}

function findAdaptiveKey(methods) {
  return methods.find((method) => {
    const key = canonicalName(method.key);
    const label = canonicalName(method.label);
    return key === "adaptive" || label === "adaptive_postsmooth" || label === "adaptive_postsmooth";
  })?.key || methods[1]?.key || methods[0]?.key || null;
}

function bestMethod(data) {
  if (!data?.methods?.length) return null;
  return data.methods
    .map((method) => ({ ...method, meanValue: data.summary.methodMeans[method.key] }))
    .filter((method) => method.meanValue !== null)
    .sort((a, b) => b.meanValue - a.meanValue)[0] || null;
}

function getAnalysisCompareKey(data, selectedKey) {
  const baselineKey = data.baselineKey || data.methods[0]?.key;
  if (selectedKey && selectedKey !== baselineKey) return selectedKey;
  if (data.adaptiveKey && data.adaptiveKey !== baselineKey) return data.adaptiveKey;
  return data.methods.find((method) => method.key !== baselineKey)?.key || null;
}

function buildComparisonAnalysis(data, selectedKey) {
  const baselineKey = data.baselineKey || data.methods[0]?.key;
  const compareKey = getAnalysisCompareKey(data, selectedKey);
  const baselineMethod = data.methods.find((method) => method.key === baselineKey);
  const compareMethod = data.methods.find((method) => method.key === compareKey);

  if (!baselineKey || !compareKey || !baselineMethod || !compareMethod) {
    return {
      available: false,
      message: "需要至少两个数值型方法列，才能生成自动分析结论。"
    };
  }

  const pairs = data.samples
    .map((sample) => {
      const baseline = parseNumber(sample[baselineKey]);
      const compare = parseNumber(sample[compareKey]);
      if (baseline === null || compare === null) return null;
      return {
        sample_id: sample.sample_id,
        baseline,
        compare,
        delta: compare - baseline
      };
    })
    .filter(Boolean);

  if (!pairs.length) {
    return {
      available: false,
      message: "当前基线方法和对比方法之间没有可计算的样本交集。"
    };
  }

  const baselineMean = pairs.reduce((sum, item) => sum + item.baseline, 0) / pairs.length;
  const compareMean = pairs.reduce((sum, item) => sum + item.compare, 0) / pairs.length;
  const meanDelta = pairs.reduce((sum, item) => sum + item.delta, 0) / pairs.length;
  const relativeGain = baselineMean ? (meanDelta / baselineMean) * 100 : null;
  const improved = pairs.filter((item) => item.delta > 0);
  const dropped = pairs.filter((item) => item.delta < 0);
  const bestGain = [...pairs].sort((a, b) => b.delta - a.delta)[0];
  const worstDrop = [...pairs].sort((a, b) => a.delta - b.delta)[0];

  return {
    available: true,
    baselineMethod,
    compareMethod,
    pairs,
    baselineMean,
    compareMean,
    meanDelta,
    relativeGain,
    improvedCount: improved.length,
    droppedCount: dropped.length,
    bestGain,
    worstDrop,
    conclusion:
      meanDelta >= 0
        ? `${compareMethod.label} 相对 ${baselineMethod.label} 整体呈正向提升，平均差值为 ${meanDelta.toFixed(4)}。`
        : `${compareMethod.label} 相对 ${baselineMethod.label} 整体出现下降，平均差值为 ${meanDelta.toFixed(4)}。`
  };
}

function compactAnalysis(analysis) {
  if (!analysis?.available) {
    return {
      available: false,
      message: analysis?.message || "No comparable analysis."
    };
  }
  return {
    available: true,
    baseline_method: analysis.baselineMethod.label,
    compare_method: analysis.compareMethod.label,
    sample_count: analysis.pairs.length,
    baseline_mean: analysis.baselineMean,
    compare_mean: analysis.compareMean,
    mean_delta: analysis.meanDelta,
    relative_gain: analysis.relativeGain,
    improved_count: analysis.improvedCount,
    dropped_count: analysis.droppedCount,
    best_gain: analysis.bestGain,
    worst_drop: analysis.worstDrop,
    conclusion: analysis.conclusion
  };
}

function Chart({ option, className = "chart" }) {
  const chartRef = useRef(null);

  useEffect(() => {
    if (!chartRef.current) return undefined;
    const chart = echarts.init(chartRef.current);
    chart.setOption(option, true);
    const resize = () => chart.resize();
    window.addEventListener("resize", resize);
    return () => {
      window.removeEventListener("resize", resize);
      chart.dispose();
    };
  }, [option]);

  return <div ref={chartRef} className={className} />;
}

function MetricCard({ label, value, detail, tone = "teal" }) {
  return (
    <div className={`metric-card ${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      <p>{detail}</p>
    </div>
  );
}

function SampleCard({ sample, selected, onClick, baseKey, compareKey, methods }) {
  const baseline = baseKey ? parseNumber(sample[baseKey]) : null;
  const compare = compareKey ? parseNumber(sample[compareKey]) : null;
  const delta = baseline !== null && compare !== null ? compare - baseline : null;
  const status = sample.triggered ? "triggered" : delta === null || delta >= 0 ? "up" : "down";
  const baseLabel = methods.find((method) => method.key === baseKey)?.label || "Base";
  const compareLabel = methods.find((method) => method.key === compareKey)?.label || "Compare";

  return (
    <button className={`sample-card ${status} ${selected ? "selected" : ""}`} onClick={onClick}>
      <div className="sample-card-top">
        <strong>{sample.sample_id}</strong>
        <span>{sample.triggered ? "Trigger" : delta === null ? "Data" : delta >= 0 ? "Improved" : "Drop"}</span>
      </div>
      <div className="sample-values">
        <span>{baseLabel} {formatNumber(baseline, 3)}</span>
        <span>{compareLabel} {formatNumber(compare, 3)}</span>
      </div>
      <div className={delta === null || delta >= 0 ? "delta positive" : "delta negative"}>
        {delta === null ? "view" : `${delta >= 0 ? "+" : ""}${delta.toFixed(4)}`}
      </div>
    </button>
  );
}

function Header({ active, setActive }) {
  const tabs = [
    ["home", "研究概览"],
    ["method", "方法流程"],
    ["atlas", "DLPFC Atlas"],
    ["compare", "方法对比"],
    ["cases", "案例分析"]
  ];

  return (
    <header className="site-header">
      <div>
        <p className="eyebrow">Spatial Transcriptomics Dashboard</p>
        <h1>空间转录组空间域识别可视化分析平台</h1>
      </div>
      <nav>
        {tabs.map(([id, label]) => (
          <button key={id} className={active === id ? "active" : ""} onClick={() => setActive(id)}>
            {label}
          </button>
        ))}
      </nav>
    </header>
  );
}

function Home({ data }) {
  const samples = data.samples;
  const baseKey = data.baselineKey || data.methods[0]?.key;
  const compareKey = data.adaptiveKey || data.methods[1]?.key || data.methods[0]?.key;
  const baseMean = baseKey ? data.summary.methodMeans[baseKey] : null;
  const compareMean = compareKey ? data.summary.methodMeans[compareKey] : null;
  const deltaMean = baseMean !== null && compareMean !== null ? compareMean - baseMean : null;
  const relativeGain = deltaMean !== null && baseMean ? (deltaMean / baseMean) * 100 : null;
  const topMethod = bestMethod(data);

  const deltaOption = {
    tooltip: { trigger: "axis" },
    grid: { top: 32, left: 46, right: 24, bottom: 48 },
    xAxis: {
      type: "category",
      data: samples.map((item) => item.sample_id),
      axisLabel: { rotate: 35 }
    },
    yAxis: { type: "value", name: baseKey && compareKey ? "Delta" : "Value" },
    series: [
      {
        type: "bar",
        data: samples.map((item) => {
          const base = parseNumber(item[baseKey]);
          const compare = parseNumber(item[compareKey]);
          return base !== null && compare !== null ? compare - base : parseNumber(item[compareKey]);
        }),
        itemStyle: {
          color: ({ value }) => (value >= 0 ? "#12805c" : "#c2410c")
        },
        markLine: {
          silent: true,
          lineStyle: { color: "#8b8b8b" },
          data: [{ yAxis: 0 }]
        }
      }
    ]
  };

  return (
    <main className="page-grid">
      <section className="hero-card">
        <p className="eyebrow">Thesis Result Explorer</p>
        <h2>基于聚类置信度的自适应后平滑结果展示</h2>
        <p>
          当前数据源为 <b>{data.sourceName}</b>。页面支持上传新的 JSON 或 CSV 结果文件，
          上传后会自动识别样本列和方法列，并动态更新样本卡片、方法对比图和指标摘要。
        </p>
        <div className="flow">
          <span>ST 数据输入</span>
          <b>→</b>
          <span>STAGATE 嵌入</span>
          <b>→</b>
          <span>共识聚类</span>
          <b>→</b>
          <span>置信度估计</span>
          <b>→</b>
          <span>自适应后平滑</span>
        </div>
      </section>

      <section className="metric-grid">
        <MetricCard
          label="已识别样本"
          value={`${data.summary.sampleCount}`}
          detail={`当前文件包含 ${data.methods.length} 个可比较方法列`}
        />
        <MetricCard
          label="主对比 mean"
          value={baseMean !== null && compareMean !== null ? `${baseMean.toFixed(4)} → ${compareMean.toFixed(4)}` : "-"}
          detail={deltaMean !== null ? `平均差值 ${deltaMean.toFixed(4)}${relativeGain !== null ? `，约 ${relativeGain.toFixed(1)}%` : ""}` : "需要至少两个数值型方法列"}
          tone="blue"
        />
        <MetricCard
          label="当前最高均值方法"
          value={topMethod ? formatNumber(topMethod.meanValue, 4) : "-"}
          detail={topMethod ? topMethod.label : "未识别到可比较方法"}
          tone="gold"
        />
      </section>

      <section className="panel wide">
        <div className="section-title">
          <h3>样本级主对比差值</h3>
          <p>默认比较基线方法与 Adaptive 方法；上传新文件后，会根据识别到的方法列自动重算。</p>
        </div>
        <Chart option={deltaOption} />
      </section>
    </main>
  );
}

function MethodFlow() {
  const steps = [
    {
      title: "1. 数据图建模",
      text: "将空间转录组切片表示为图结构，spot 作为节点，空间邻近关系作为边，基因表达矩阵作为节点特征。"
    },
    {
      title: "2. STAGATE 表示学习",
      text: "利用 STAGATE 在空间邻接图上传播表达信息，得到兼顾表达特征与空间结构的低维潜表示。"
    },
    {
      title: "3. 共识聚类",
      text: "在同一嵌入上使用多个随机种子运行 mclust，并选择与其他划分整体最一致的结果作为初始标签。"
    },
    {
      title: "4. 置信度估计",
      text: "根据每个 spot 到所属簇中心和最近其他簇中心的距离差，判断该 spot 的聚类归属是否可靠。"
    },
    {
      title: "5. 自适应后平滑",
      text: "只对低置信度区域施加空间传播，并结合样本级触发机制，降低对清晰结构区域的破坏。"
    }
  ];

  return (
    <main className="method-page">
      <section className="method-hero">
        <div>
          <p className="eyebrow">Method Overview</p>
          <h2>从“统一平滑”改成“有选择地修正”</h2>
          <p>
            这个页面用于解释论文方法本身。本文没有重新训练一个复杂主干网络，
            而是在 STAGATE 嵌入结果之后，加入共识聚类、聚类置信度和自适应后平滑，
            重点解决边界 spot 容易误分的问题。
          </p>
        </div>
        <div className="method-position-card">
          <span>论文定位</span>
          <strong>轻量后处理增强</strong>
          <p>主干网络保持 STAGATE，改进集中在聚类稳定性、置信度估计和传播范围控制。</p>
        </div>
      </section>

      <section className="view-grid">
        <div className="view-card">
          <span>Expression View</span>
          <h3>表达视图</h3>
          <p>由基因表达矩阵刻画，提供不同 spot 在转录组层面的相似性信息。</p>
        </div>
        <div className="view-card">
          <span>Spatial View</span>
          <h3>空间拓扑视图</h3>
          <p>由空间邻接图刻画，反映组织切片中 spot 的局部连续结构。</p>
        </div>
        <div className="view-card">
          <span>Confidence View</span>
          <h3>置信度视图</h3>
          <p>由聚类边际差值构造，用来识别边界区域和不确定 spot。</p>
        </div>
      </section>

      <section className="pipeline-panel">
        <div className="section-title">
          <h3>算法流程</h3>
          <p>页面按论文第三章的方法逻辑组织，方便从整体上理解每一步的作用。</p>
        </div>
        <div className="method-flow-grid">
          {steps.map((step) => (
            <article className="method-step" key={step.title}>
              <h4>{step.title}</h4>
              <p>{step.text}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="method-notes">
        <div className="note-card">
          <h3>为什么不是重新设计 backbone？</h3>
          <p>
            论文主线强调在强基线 STAGATE 之上做增强。这样可以把实验差异集中到后处理策略本身，
            避免主干网络训练波动影响结论，也更符合“简单、可插拔、易复现”的实现目标。
          </p>
        </div>
        <div className="note-card warning">
          <h3>方法边界</h3>
          <p>
            对 151671 和 Human Breast Cancer 的结果说明，后处理增强不是所有样本都有效。
            当基线结构已经清晰，或组织形态高度非层状时，额外传播可能带来过平滑风险。
          </p>
        </div>
      </section>
    </main>
  );
}

function Atlas({ data, selectedId, setSelectedId }) {
  const samples = data.samples;
  const selected = samples.find((item) => item.sample_id === selectedId) || samples[0];
  const baseKey = data.baselineKey || data.methods[0]?.key;
  const compareKey = data.adaptiveKey || data.methods[1]?.key || data.methods[0]?.key;

  return (
    <main className="page-grid atlas-layout">
      <section className="panel">
        <div className="section-title">
          <h3>DLPFC 12 切片总览</h3>
          <p>点击样本卡片查看对应指标。上传自定义文件后，这里会展示上传文件中的样本。</p>
        </div>
        <div className="sample-grid">
          {samples.map((sample) => (
            <SampleCard
              key={sample.sample_id}
              sample={sample}
              selected={sample.sample_id === selected.sample_id}
              onClick={() => setSelectedId(sample.sample_id)}
              baseKey={baseKey}
              compareKey={compareKey}
              methods={data.methods}
            />
          ))}
        </div>
      </section>

      <section className="panel sticky-panel">
        <div className="section-title">
          <h3>样本 {selected.sample_id}</h3>
          <p>{selected.triggered ? "该样本触发风险机制。" : "该样本未触发风险机制或未提供触发字段。"}</p>
        </div>
        <dl className="detail-list">
          {data.methods.map((method) => (
            <div key={method.key}><dt>{method.label}</dt><dd>{formatNumber(selected[method.key], 6)}</dd></div>
          ))}
          {selected.base_stability !== undefined && <div><dt>Baseline Stability</dt><dd>{formatNumber(selected.base_stability, 3)}</dd></div>}
          {selected.view_consistency !== undefined && <div><dt>View Consistency</dt><dd>{formatNumber(selected.view_consistency, 3)}</dd></div>}
        </dl>
      </section>
    </main>
  );
}

function Comparator({ data, setData, defaultData, selectedId, setSelectedId, selectedMethod, setSelectedMethod }) {
  const [uploadStatus, setUploadStatus] = useState("");
  const [dbStatus, setDbStatus] = useState("数据库未连接");
  const [savedDatasets, setSavedDatasets] = useState([]);
  const [selectedSavedId, setSelectedSavedId] = useState("");
  const [adminToken, setAdminToken] = useState(() => getStoredAdminToken());
  const sample = data.samples.find((item) => item.sample_id === selectedId) || data.samples[0];
  const method = data.methods.find((item) => item.key === selectedMethod) || data.methods[0];
  const analysis = buildComparisonAnalysis(data, selectedMethod);
  const values = data.methods.map((item) => parseNumber(sample[item.key]));
  const maxValue = Math.max(...values.filter((value) => value !== null), 0.75);
  const yMax = Math.min(1, Math.max(0.3, Math.ceil((maxValue + 0.06) * 10) / 10));

  const option = {
    tooltip: { trigger: "axis" },
    grid: { top: 46, left: 56, right: 24, bottom: 48 },
    xAxis: { type: "category", data: data.methods.map((item) => item.label) },
    yAxis: {
      type: "value",
      min: 0,
      max: yMax,
      name: "metric",
      nameGap: 18,
      nameTextStyle: { color: "#66736f", fontSize: 12 }
    },
    series: [
      {
        type: "bar",
        data: values,
        itemStyle: {
          color: ({ dataIndex }) => data.methods[dataIndex]?.key === method?.key ? "#0f766e" : data.methods[dataIndex]?.color
        },
        label: { show: true, position: "top", formatter: ({ value }) => Number(value).toFixed(3) }
      }
    ]
  };

  const handleUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const normalized = normalizeFileText(text, file.name);
      setData(normalized);
      setSelectedId(normalized.samples[0]?.sample_id || "");
      setSelectedMethod(normalized.adaptiveKey || normalized.methods[0]?.key || "");
      setUploadStatus(`已载入 ${file.name}：${normalized.samples.length} 个样本，${normalized.methods.length} 个方法列。`);
    } catch (error) {
      setUploadStatus(`读取失败：${error.message}`);
    } finally {
      event.target.value = "";
    }
  };

  const baseValue = data.baselineKey ? parseNumber(sample[data.baselineKey]) : null;
  const methodValue = method ? parseNumber(sample[method.key]) : null;
  const gain = baseValue !== null && methodValue !== null && method.key !== data.baselineKey ? methodValue - baseValue : null;

  const refreshSavedDatasets = async () => {
    try {
      const payload = await apiRequest("/datasets");
      setSavedDatasets(payload.datasets || []);
      setSelectedSavedId((current) => current || payload.datasets?.[0]?.id?.toString() || "");
      setDbStatus(`数据库已连接，已有 ${payload.datasets?.length || 0} 个数据集。`);
    } catch (error) {
      setDbStatus(`数据库未连接：${error.message}`);
    }
  };

  useEffect(() => {
    refreshSavedDatasets();
  }, []);

  const handleAdminTokenChange = (event) => {
    const value = event.target.value;
    setAdminToken(value);
    setStoredAdminToken(value);
  };

  const handleSaveCurrentDataset = async () => {
    if (!getStoredAdminToken()) {
      setDbStatus("请先输入管理密码，再保存数据。");
      return;
    }
    try {
      const payload = await apiRequest("/datasets", {
        method: "POST",
        body: JSON.stringify({
          name: data.sourceName || "ST visual dataset",
          dataset: data,
          analysis: compactAnalysis(analysis)
        })
      });
      setDbStatus(`已保存到数据库：#${payload.id} ${payload.name}`);
      await refreshSavedDatasets();
    } catch (error) {
      setDbStatus(`保存失败：${error.message}`);
    }
  };

  const handleLoadSavedDataset = async () => {
    if (!selectedSavedId) {
      setDbStatus("请先选择一个历史数据集。");
      return;
    }
    try {
      const payload = await apiRequest(`/datasets/${selectedSavedId}`);
      const loaded = payload.dataset;
      setData(loaded);
      setSelectedId(loaded.samples?.[0]?.sample_id || "");
      setSelectedMethod(loaded.adaptiveKey || loaded.methods?.[0]?.key || "");
      setDbStatus(`已读取数据库数据集：#${payload.id} ${payload.name}`);
    } catch (error) {
      setDbStatus(`读取失败：${error.message}`);
    }
  };

  const handleDeleteSavedDataset = async () => {
    if (!selectedSavedId) {
      setDbStatus("请先选择一个历史数据集。");
      return;
    }
    if (!getStoredAdminToken()) {
      setDbStatus("请先输入管理密码，再删除数据。");
      return;
    }
    try {
      await apiRequest(`/datasets/${selectedSavedId}`, { method: "DELETE" });
      setDbStatus(`已删除数据集 #${selectedSavedId}`);
      setSelectedSavedId("");
      await refreshSavedDatasets();
    } catch (error) {
      setDbStatus(`删除失败：${error.message}`);
    }
  };

  return (
    <main className="page-grid">
      <section className="panel">
        <div className="section-title">
          <h3>方法对比</h3>
          <p>上传结果文件后，系统会自动识别方法列，并支持按样本和方法动态切换。</p>
        </div>
        <div className="compare-toolbar wide-toolbar">
          <label htmlFor="sample-select">当前样本</label>
          <select id="sample-select" className="select" value={sample.sample_id} onChange={(event) => setSelectedId(event.target.value)}>
            {data.samples.map((item) => (
              <option key={item.sample_id} value={item.sample_id}>
                {item.sample_id}
              </option>
            ))}
          </select>
          <label htmlFor="method-select">重点方法</label>
          <select id="method-select" className="select" value={method?.key || ""} onChange={(event) => setSelectedMethod(event.target.value)}>
            {data.methods.map((item) => (
              <option key={item.key} value={item.key}>
                {item.label}
              </option>
            ))}
          </select>
        </div>
        <Chart option={option} className="chart compare-chart" />
      </section>

      <section className="panel">
        <div className="section-title">
          <h3>数据文件与当前选择</h3>
          <p>支持宽表 CSV、长表 CSV 或 JSON。上传只影响当前浏览器页面，不会改动原始文件。</p>
        </div>

        <label className="upload-card">
          <input type="file" accept=".json,.csv,application/json,text/csv" onChange={handleUpload} />
          <span>上传 JSON / CSV 结果文件</span>
          <small>需要包含样本列和至少一个数值型方法列</small>
        </label>

        <div className="upload-actions">
          <button type="button" className="secondary-button" onClick={() => {
            setData(defaultData);
            setSelectedId(defaultData.samples[0]?.sample_id || "");
            setSelectedMethod(defaultData.adaptiveKey || defaultData.methods[0]?.key || "");
            setUploadStatus("已恢复内置演示数据。");
          }}>
            恢复内置数据
          </button>
          {uploadStatus && <span className={uploadStatus.startsWith("读取失败") ? "upload-status error" : "upload-status"}>{uploadStatus}</span>}
        </div>

        <div className="db-panel">
          <div className="db-panel-header">
            <div>
              <span>数据库历史</span>
              <strong>保存和读取上传结果</strong>
            </div>
            <button type="button" className="secondary-button" onClick={refreshSavedDatasets}>
              刷新
            </button>
          </div>
          <div className="db-token-row">
            <label htmlFor="admin-token-input">管理密码</label>
            <input
              id="admin-token-input"
              className="admin-token-input"
              type="password"
              value={adminToken}
              onChange={handleAdminTokenChange}
              placeholder="保存 / 删除时填写"
              autoComplete="current-password"
            />
            <span>查看公开，保存和删除需要密码。</span>
          </div>
          <div className="db-actions">
            <button type="button" className="primary-button" onClick={handleSaveCurrentDataset}>
              保存当前数据
            </button>
            <select className="select db-select" value={selectedSavedId} onChange={(event) => setSelectedSavedId(event.target.value)}>
              <option value="">选择历史数据集</option>
              {savedDatasets.map((item) => (
                <option key={item.id} value={item.id}>
                  #{item.id} {item.name} ({item.sample_count} samples)
                </option>
              ))}
            </select>
            <button type="button" className="secondary-button" onClick={handleLoadSavedDataset}>
              读取
            </button>
            <button type="button" className="danger-button" onClick={handleDeleteSavedDataset}>
              删除
            </button>
          </div>
          <p className={dbStatus.includes("失败") || dbStatus.includes("未连接") || dbStatus.includes("密码") ? "db-status error" : "db-status"}>
            {dbStatus}
          </p>
        </div>

        <div className="selection-summary">
          <div>
            <span>当前数据源</span>
            <strong>{data.sourceName}</strong>
          </div>
          <div>
            <span>样本 / 方法</span>
            <strong>{data.samples.length} / {data.methods.length}</strong>
          </div>
          <div>
            <span>{method?.label || "当前方法"}</span>
            <strong>{formatNumber(methodValue, 4)}</strong>
          </div>
          <div>
            <span>相对基线差值</span>
            <strong className={gain === null || gain >= 0 ? "positive" : "negative"}>{gain === null ? "-" : `${gain >= 0 ? "+" : ""}${gain.toFixed(4)}`}</strong>
          </div>
        </div>

        <div className="auto-analysis">
          <div className="analysis-heading">
            <span>自动分析结论</span>
            <strong>
              {analysis.available
                ? `${analysis.compareMethod.label} vs ${analysis.baselineMethod.label}`
                : "等待可比较数据"}
            </strong>
          </div>
          {analysis.available ? (
            <>
              <p>{analysis.conclusion}</p>
              <div className="analysis-grid">
                <div>
                  <span>平均差值</span>
                  <strong className={analysis.meanDelta >= 0 ? "positive" : "negative"}>
                    {analysis.meanDelta >= 0 ? "+" : ""}
                    {analysis.meanDelta.toFixed(4)}
                  </strong>
                  <small>{analysis.relativeGain === null ? "无相对比例" : `约 ${analysis.relativeGain.toFixed(1)}%`}</small>
                </div>
                <div>
                  <span>提升样本</span>
                  <strong>{analysis.improvedCount}/{analysis.pairs.length}</strong>
                  <small>下降 {analysis.droppedCount} 个</small>
                </div>
                <div>
                  <span>提升最大</span>
                  <strong>{analysis.bestGain.sample_id}</strong>
                  <small className="positive">+{analysis.bestGain.delta.toFixed(4)}</small>
                </div>
                <div>
                  <span>下降最大</span>
                  <strong>{analysis.worstDrop.sample_id}</strong>
                  <small className={analysis.worstDrop.delta >= 0 ? "positive" : "negative"}>
                    {analysis.worstDrop.delta >= 0 ? "+" : ""}
                    {analysis.worstDrop.delta.toFixed(4)}
                  </small>
                </div>
              </div>
            </>
          ) : (
            <p>{analysis.message}</p>
          )}
        </div>

        <div className="method-chips">
          {data.methods.map((item) => (
            <button
              key={item.key}
              type="button"
              className={item.key === method?.key ? "active-chip" : ""}
              onClick={() => setSelectedMethod(item.key)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </section>
    </main>
  );
}

function Cases({ data }) {
  return (
    <main className="case-stack">
      <section className="case-card">
        <div>
          <p className="eyebrow">Success Case</p>
          <h3>151674：复杂边界样本的成功修正</h3>
          <p>
            Adaptive PostSmooth 将 refined ARI 从 0.333450 提升到 0.432091。node alpha
            主要集中在边界附近，说明平滑能力更多用于修正低置信度区域，而不是无差别改变全图结构。
          </p>
        </div>
        <img src="/figures/adaptive_fig2_success_case_151674.png" alt="151674 success case" />
      </section>

      <section className="case-card">
        <div>
          <p className="eyebrow">Failure and Boundary</p>
          <h3>151671：常规 Adaptive 的过平滑风险</h3>
          <p>
            该样本的基线结构已经较清晰，常规 Adaptive 由 0.668817 降至 0.554849。
            Trigger-MV 后回升到 0.666228，说明样本级触发机制可以缓解部分过平滑问题。
          </p>
        </div>
        <img src="/figures/adaptive_fig3_failure_case_151671.png" alt="151671 failure case" />
      </section>

      <section className="case-card">
        <div>
          <p className="eyebrow">Generalization Boundary</p>
          <h3>Human Breast Cancer：复杂非层状组织</h3>
          <p>
            Human Breast Cancer 中，Adaptive 结果由 0.4029 降至 0.3604。这个补充实验说明，
            当前规则在复杂肿瘤组织上仍有适用边界，更适合作为论文中的泛化性和局限性讨论。
          </p>
          <p className="paragraph">{data.breastCancer?.note || "当前上传数据不包含 Breast Cancer 补充说明。"}</p>
        </div>
        <div className="dual-images">
          <img src="/figures/human_breast_cancer_domain_compare.png" alt="breast cancer domain comparison" />
          <img src="/figures/human_breast_cancer_node_alpha.png" alt="breast cancer node alpha" />
        </div>
      </section>
    </main>
  );
}

function App() {
  const [data, setData] = useState(null);
  const [defaultData, setDefaultData] = useState(null);
  const [active, setActive] = useState("home");
  const [selectedId, setSelectedId] = useState("");
  const [selectedMethod, setSelectedMethod] = useState("");

  useEffect(() => {
    fetch("/data/dlpfc_results.json")
      .then((response) => response.json())
      .then((raw) => {
        const normalized = normalizeDataset(raw, "内置 DLPFC 演示数据");
        setData(normalized);
        setDefaultData(normalized);
        setSelectedId(normalized.samples[0]?.sample_id || "");
        setSelectedMethod(normalized.adaptiveKey || normalized.methods[0]?.key || "");
      });
  }, []);

  useEffect(() => {
    if (!data) return;
    if (!data.samples.some((sample) => sample.sample_id === selectedId)) {
      setSelectedId(data.samples[0]?.sample_id || "");
    }
    if (!data.methods.some((method) => method.key === selectedMethod)) {
      setSelectedMethod(data.adaptiveKey || data.methods[0]?.key || "");
    }
  }, [data, selectedId, selectedMethod]);

  if (!data || !defaultData) {
    return <div className="loading">加载实验结果...</div>;
  }

  return (
    <div className="app">
      <Header active={active} setActive={setActive} />
      {active === "home" && <Home data={data} />}
      {active === "method" && <MethodFlow />}
      {active === "atlas" && <Atlas data={data} selectedId={selectedId} setSelectedId={setSelectedId} />}
      {active === "compare" && (
        <Comparator
          data={data}
          setData={setData}
          defaultData={defaultData}
          selectedId={selectedId}
          setSelectedId={setSelectedId}
          selectedMethod={selectedMethod}
          setSelectedMethod={setSelectedMethod}
        />
      )}
      {active === "cases" && <Cases data={data} />}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
