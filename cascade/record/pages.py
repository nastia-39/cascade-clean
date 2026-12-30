"""The pages of the dashboard (``Pages``): the runs, a page per run, the experiments and a page
per experiment, each made as one HTML document from the store.

The index is the table of the runs (status, timing, what each ran, its scores, the experiments
it is in), each row leading to the run's page: the settings, a row of tiles, three plots over
the temperatures (``−ℓ`` on the data with the held-out score, the temperature, the atoms of
every level), the animation (the fit drawn over the data and the truth, one frame per fit
kept; ``cascade.record.frames``) and the evaluation.  An experiment's page compares its runs.

The rows are embedded as JSON and drawn in the browser with Plotly, which the page loads from
its CDN.  A page asks ``cascade.record.dashboard`` for more while a run is going.  Light and dark
follow the system.
"""

# ruff: noqa: E501  — HTML, CSS and JavaScript as text; the strings are what they are

from __future__ import annotations

import html
import json
import math
import time
from typing import Any

from .frames import TREE_NODES
from .labels import method_label, scene_label, varying
from .store import Store

__all__ = ["LAYOUT_KEY", "PAGE_SIZE", "Pages"]

PLOTLY = "https://cdn.plot.ly/plotly-2.35.2.min.js"

CSS = """
:root {
  --bg: #f6f6f4; --surface: #ffffff; --surface-2: #f2f2ef; --border: #e4e4e0; --border-strong: #d4d4cf;
  --text: #1c1c1e; --muted: #6c6c72; --faint: #9b9ba1; --accent: #3b5bdb; --accent-soft: #e8edff;
  --good: #1f9d55; --good-soft: #e3f5ea; --warn: #b8730a; --warn-soft: #fcf1dc; --bad: #d14343; --bad-soft: #fbe7e7;
  --nll: #2f4a6d; --temp: #c0562b; --eval: #b8730a;
  --shadow: 0 1px 2px rgba(20, 20, 30, .04), 0 2px 8px rgba(20, 20, 30, .04);
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #111214; --surface: #1a1b1f; --surface-2: #222328; --border: #2b2c32; --border-strong: #3a3b42;
    --text: #e9e9ec; --muted: #a0a0a8; --faint: #6e6e76; --accent: #8098ff; --accent-soft: #232a45;
    --good: #45cf82; --good-soft: #17301f; --warn: #f0aa45; --warn-soft: #33270f; --bad: #ff6f6f; --bad-soft: #3a1a1a;
    --nll: #a6bde6; --temp: #f2925f; --eval: #f0aa45;
    --shadow: none;
    color-scheme: dark;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif; -webkit-font-smoothing: antialiased; }
main { max-width: 1200px; margin: 0 auto; padding: 28px 24px 64px; }
a { color: var(--accent); text-decoration: none; } a:hover { text-decoration: underline; }
h1 { font-size: 24px; font-weight: 650; letter-spacing: -.01em; margin: 0; }
h2 { font-size: 15px; font-weight: 600; margin: 0 0 2px; }
h2 small, .sub { color: var(--muted); font-weight: 400; font-size: 13px; }
small { color: var(--muted); }
.back { display: inline-block; font-size: 13px; color: var(--muted); margin-bottom: 14px; }
.head { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
.head .grow { flex: 1; }
.id { color: var(--faint); font: 500 13px var(--mono); }
table.grid a.id { color: var(--muted); }
.meta { color: var(--muted); font-size: 13px; margin: 0 0 20px; font-family: var(--mono); word-break: break-all; }

.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow); padding: 16px 18px; margin: 16px 0; }
.card > header { display: flex; align-items: baseline; gap: 10px; margin-bottom: 6px; }
.card.flush { padding: 0; overflow: hidden; }
.card.flush > header { padding: 14px 18px 4px; }

.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 18px 0; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow); padding: 12px 14px; }
.tile .label { color: var(--muted); font-size: 12px; }
.tile .value { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: -.01em; margin-top: 2px; }
.tile .value.small { font-size: 18px; }
.tile .hint { color: var(--faint); font-size: 12px; font-variant-numeric: tabular-nums; }

.table-wrap { overflow-x: auto; }
.scroll { max-height: 420px; overflow-y: auto; }
table.grid { border-collapse: separate; border-spacing: 0; width: 100%; font-size: 13px; }
table.grid th, table.grid td { padding: 8px 12px; text-align: left; white-space: nowrap; border-bottom: 1px solid var(--border); }
table.grid th { position: sticky; top: 0; z-index: 1; background: var(--surface-2); color: var(--muted); font-weight: 600; font-size: 12px; }
table.grid th[data-key] { cursor: pointer; user-select: none; }
table.grid th[data-key]:hover { color: var(--text); }
table.grid.index th { position: sticky; }
table.grid.index th[draggable="true"] { cursor: grab; }
table.grid.index th.drop-before { box-shadow: inset 3px 0 0 var(--accent); }
table.grid.index th.drop-after { box-shadow: inset -3px 0 0 var(--accent); }
table.grid.index th.dragging { opacity: .45; }
.col-resize { position: absolute; top: 0; right: -4px; width: 9px; height: 100%; cursor: col-resize; z-index: 2; }
.col-resize:hover, .col-resize.active { background: color-mix(in srgb, var(--accent) 35%, transparent); }
table.grid.index.fixed { table-layout: fixed; width: auto; }
table.grid.index.fixed td, table.grid.index.fixed th { overflow: hidden; text-overflow: ellipsis; }
table.grid th[data-dir]::after { content: " ↓"; color: var(--accent); } table.grid th[data-dir="asc"]::after { content: " ↑"; }
.commit { font: 12px var(--mono); color: var(--muted); } .commit.dirty { color: var(--warn); }
table.grid tbody tr:hover td { background: var(--surface-2); }
table.grid tbody tr:last-child td { border-bottom: none; }
table.grid td.num, table.grid th.num { text-align: right; font-variant-numeric: tabular-nums; }
table.grid td.mono { font-family: var(--mono); font-size: 12px; color: var(--muted); }
table.grid tr.error td { color: var(--bad); background: var(--bad-soft); white-space: normal; font-family: var(--mono); font-size: 12px; }
table.grid a.name { font-weight: 600; color: var(--text); }

.pill, .status { display: inline-flex; align-items: center; gap: 6px; border-radius: 999px; padding: 1px 9px; font-size: 12px; font-weight: 600; line-height: 1.6; }
.status::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.status-done, .pill.born { color: var(--good); background: var(--good-soft); }
.status-failed, .pill.blocked { color: var(--bad); background: var(--bad-soft); }
.status-running { color: var(--warn); background: var(--warn-soft); }
.status-running::before { animation: pulse 1.4s ease-in-out infinite; }
.status-pending, .status-stopped, .pill.refused { color: var(--muted); background: var(--surface-2); }
@keyframes pulse { 50% { opacity: .25; } }

.q { font-weight: 600; }
.q-good { color: var(--good); } .q-ok { color: var(--warn); } .q-bad { color: var(--bad); }

.params { display: flex; flex-wrap: wrap; gap: 6px; min-width: 30em; max-width: 46em; white-space: normal; }
.kv { display: inline-flex; font: 12px/1.7 var(--mono); background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px; padding: 0 7px; color: var(--text); }
.kv b { font-weight: 500; color: var(--muted); margin-right: 5px; }
.pgroups { display: grid; grid-template-columns: max-content 1fr; gap: 4px 10px; align-items: baseline; min-width: 30em; max-width: 52em; white-space: normal; }
.pgroups .params { min-width: 0; max-width: none; }
.pg-name { font: 600 11px/1.7 var(--mono); color: var(--muted); text-align: right; cursor: help; }
.setup { font: 12px/1.55 var(--mono); white-space: nowrap; }
.setup .fit { color: var(--muted); }
.setup summary { list-style: none; cursor: pointer; width: max-content; }
.setup summary::-webkit-details-marker { display: none; }
.setup summary .more { margin-left: 10px; font-size: 11px; color: var(--accent); }
.setup summary .more::before { content: "▸ "; }
.setup details[open] summary .more::before { content: "▾ "; }
.setup details[open] { white-space: normal; padding: 4px 0 2px; }

.plot { width: 100%; height: 250px; }
.plot.dyn { height: 520px; }
.controls { display: flex; align-items: center; gap: 10px; margin-top: 6px; flex-wrap: wrap; }
.controls button { font: 600 13px/1 inherit; color: var(--text); background: var(--surface-2); border: 1px solid var(--border-strong); border-radius: 7px; padding: 6px 11px; cursor: pointer; min-width: 44px; }
.controls button:hover { border-color: var(--accent); color: var(--accent); }
.controls input[type=range] { flex: 1; min-width: 160px; accent-color: var(--accent); }
.controls select { font: 13px inherit; color: var(--text); background: var(--surface-2); border: 1px solid var(--border-strong); border-radius: 7px; padding: 5px 7px; }
.controls .info { color: var(--muted); font: 12px var(--mono); white-space: nowrap; }
.controls label { display: inline-flex; align-items: center; gap: 4px; font-size: 13px; color: var(--muted); cursor: pointer; }
.controls [hidden] { display: none; }
.controls .info b { color: var(--text); font-weight: 600; }

button.del { font: 600 12px/1 inherit; color: var(--bad); background: transparent; border: 1px solid color-mix(in srgb, var(--bad) 45%, transparent); border-radius: 7px; padding: 6px 10px; cursor: pointer; }
button.del:hover { background: var(--bad); color: #fff; border-color: var(--bad); }
.pager { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin: 10px 0; font-size: 13px; color: var(--muted); }
.pager:empty { display: none; }
.pager .range { margin-right: 8px; font-variant-numeric: tabular-nums; }
.pager button { font: 500 12px/1 var(--mono); min-width: 28px; padding: 6px 8px; color: var(--text); background: var(--surface); border: 1px solid var(--border); border-radius: 7px; cursor: pointer; }
.pager button:hover:not(:disabled) { border-color: var(--border-strong); background: var(--surface-2); }
.pager button.cur { color: var(--accent); background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 45%, transparent); }
.pager button:disabled { opacity: .4; cursor: default; }
.pager .gap { padding: 0 4px; }
.pager button.reset-cols { font-family: inherit; color: var(--muted); margin-left: auto; }
.pager button.reset-cols + label { margin-left: 8px; }
.pager label { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; }
.pager select { font: inherit; color: var(--text); background: var(--surface); border: 1px solid var(--border); border-radius: 7px; padding: 4px 6px; }
.empty { color: var(--muted); padding: 6px 0; margin: 0; }
.note { color: var(--muted); font-size: 13px; padding: 10px 18px 14px; margin: 0; }
.tabs { display: flex; gap: 4px; margin-bottom: 14px; }
.tabs a { font-size: 13px; font-weight: 600; color: var(--muted); padding: 5px 12px; border-radius: 8px; border: 1px solid transparent; }
.tabs a:hover { text-decoration: none; color: var(--text); background: var(--surface-2); }
.tabs a.cur { color: var(--accent); background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 35%, transparent); }
.chips { display: inline-flex; flex-wrap: wrap; gap: 4px; }
.chip { font: 500 11px/1.7 var(--mono); padding: 0 7px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); }
.chip:hover { text-decoration: none; filter: brightness(1.05); }
.unnamed { color: var(--faint); font-weight: 400; font-style: italic; }
.labels { margin: 0 0 6px; color: var(--muted); font-size: 13px; }
.labels .mono, td.mono, .mono { font-family: var(--mono); font-size: 12px; }
.pickbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 14px; margin: 10px 0; border-radius: 10px;
  background: var(--accent-soft); border: 1px solid color-mix(in srgb, var(--accent) 35%, transparent); font-size: 13px; }
.pickbar[hidden] { display: none; }
.pickbar .count { font-weight: 600; }
.pickbar input, .pickbar select, .controls input, .field textarea, input.label-edit {
  font: 13px inherit; color: var(--text); background: var(--surface); border: 1px solid var(--border-strong); border-radius: 7px; padding: 5px 8px; }
.pickbar button { font: 600 13px/1 inherit; color: var(--text); background: var(--surface); border: 1px solid var(--border-strong); border-radius: 7px; padding: 6px 11px; cursor: pointer; }
.pickbar button.go { color: #fff; background: var(--accent); border-color: var(--accent); }
.pickbar .info, .controls .info { color: var(--muted); font-size: 12px; }
input.pick { accent-color: var(--accent); cursor: pointer; }
input.label-edit { width: 14em; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; vertical-align: middle; background: var(--faint); }
.fields { display: grid; gap: 10px; }
.field { display: grid; gap: 4px; }
.field > span { font-size: 12px; font-weight: 600; color: var(--muted); }
.field textarea { width: 100%; resize: vertical; font: 14px/1.5 inherit; }
.field p { margin: 0; white-space: pre-wrap; }
.controls .grow { flex: 1; }
h1[contenteditable] { outline: none; border-radius: 6px; padding: 0 4px; margin-left: -4px; }
h1[contenteditable]:hover, h1[contenteditable]:focus { background: var(--surface-2); }
a.xcard { display: block; color: var(--text); }
a.xcard:hover { text-decoration: none; border-color: var(--border-strong); }
.xcard header { flex-wrap: wrap; }
.xcard .grow { flex: 1; }
.xcard .question { margin: 4px 0 0; }
.xcard .conclusion { margin: 6px 0 0; color: var(--good); }
.xcard .members { margin: 6px 0 0; color: var(--muted); font-size: 12px; font-family: var(--mono); }
th.param { color: var(--accent); }
"""

JS = r"""
const RUNS = {};   // id → {steps, levels, status, elapsed, kl, kl_se}
const LEVEL_COLORS = ["#3b5bdb", "#e8590c", "#2b8a3e", "#ae3ec9", "#0c8599", "#c2255c"];

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function fmtT(v) { return v >= 0.01 ? v.toPrecision(3) : v.toExponential(2); }
// t against the noise floor σ²: t/σ² = SNR / SNR(t), with SNR(t) = Σ s_l² / (t d) the
// signal-to-noise ratio the kernel pretends; the run ends near t ≈ σ² (null without σ)
function floorRatio(run, t) { return run.sigma ? t / (run.sigma * run.sigma) : null; }
function fmtR(v) { return v >= 1e4 || v < 0.1 ? v.toExponential(1) : v.toPrecision(2); }
function quality(v) { return v == null ? "" : v < 0.1 ? "q-good" : v < 0.5 ? "q-ok" : "q-bad"; }

function layout(ylog, ytitle, xtitle = "step") {
  const grid = css("--border"), muted = css("--muted");
  const axis = {gridcolor: grid, zerolinecolor: grid, linecolor: css("--border-strong"), tickfont: {size: 11, color: muted}, automargin: true};
  return {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: {family: getComputedStyle(document.body).fontFamily, size: 12, color: css("--text")},
    margin: {l: 56, r: 12, t: 6, b: 36},
    xaxis: {...axis, title: {text: xtitle, font: {size: 11, color: muted}}},
    yaxis: {...axis, type: ylog ? "log" : "linear", title: {text: ytitle, font: {size: 11, color: muted}}},
    legend: {orientation: "h", x: 1, xanchor: "right", y: 1.02, yanchor: "bottom", font: {size: 11, color: muted}, bgcolor: "rgba(0,0,0,0)"},
    hovermode: "closest",
    hoverlabel: {bgcolor: css("--surface"), bordercolor: css("--border-strong"), font: {color: css("--text"), size: 12}},
  };
}

// what the number of a row counts: steps of the fit, or (the fits of the earlier script, one
// row a temperature) temperatures
function rowWord(run) { return run.stepwise ? "step" : "temperature"; }

// the held-out score: of the rows that were scored (null elsewhere), against their number
function evalSeries(run) {
  const x = [], y = [];
  run.steps.forEach(s => { if (s.eval_nll != null) { x.push(s.seq); y.push(s.eval_nll / run.dim); } });
  return {x, y};
}

function evalTrace(run) {
  return {...evalSeries(run), mode: "lines+markers", type: "scatter", name: "held-out −ℓ/(N·d)",
    line: {width: 1.6, color: css("--eval")}, marker: {size: 4, color: css("--eval")},
    hovertemplate: `${rowWord(run)} %{x}<br>held-out −ℓ/(N·d) %{y:.5f}<extra></extra>`};
}

function tiles(id) {
  const el = document.getElementById(`tiles${id}`);
  if (!el) return;
  const run = RUNS[id], s = run.steps, last = s[s.length - 1];
  const ev = evalSeries(run), evBest = ev.y.length ? Math.min(...ev.y) : null;
  const tile = (label, value, hint = "", cls = "") =>
    `<div class="tile"><div class="label">${label}</div><div class="value ${cls}">${value}</div><div class="hint">${hint}</div></div>`;
  el.innerHTML = [
    run.stepwise
      ? tile("Steps", last ? last.seq.toLocaleString() : "0", `${s.length.toLocaleString()} rows kept`)
      : tile("Temperatures", s.length.toLocaleString(), "one row each"),
    last && run.sigma
      ? tile("Read-out time t, vs noise σ²", `10<sup>${Math.log10(floorRatio(run, last.t)).toFixed(1)}</sup> σ²`,
          `${Math.log10(floorRatio(run, last.t)).toFixed(1)} decades above the floor (from ${Math.log10(floorRatio(run, s[0].t)).toFixed(1)})`
          + (run.snr ? ` · SNR(t) ${fmtR(run.snr / floorRatio(run, last.t))} of ${fmtR(run.snr)}` : "")
          + ` · t ${fmtT(last.t)}`)
      : tile("Read-out time t", last ? fmtT(last.t) : "—", s.length ? `from ${fmtT(s[0].t)}` : ""),
    tile("−ℓ / (N·d)", last ? (last.nll / run.dim).toFixed(4) : "—", s.length ? `from ${(s[0].nll / run.dim).toFixed(4)} · per datum per dimension` : ""),
    tile("Held-out −ℓ / (N·d)", ev.y.length ? ev.y[ev.y.length - 1].toFixed(4) : "—",
      ev.y.length ? `best ${evBest.toFixed(4)} · ${ev.y.length} scores` : "no eval set"),
    tile("Alive atoms", last ? last.alive.join(" · ") : "—", "per level", "small"),
    tile("KL(truth ‖ fit) / (N·d)", run.kl == null ? "—" : (run.kl / run.dim).toPrecision(3) + (run.kl_se == null ? "" : ` ± ${(run.kl_se / run.dim).toPrecision(2)}`),
      (run.kl == null ? "" : `per datum per dimension, held-out, at σ² · ${run.kl.toPrecision(3)} per datum`) + (run.elapsed == null ? "" : ` · in ${run.elapsed.toFixed(1)} s`)),
    tile("Endpoint W₂ / floor", run.w2 == null || !run.w2_floor ? "—" : (run.w2 / run.w2_floor).toFixed(3),
      run.w2 == null ? "not scored" : `transport distance to the true endpoint law · W₂ ${run.w2.toPrecision(3)}, floor ${run.w2_floor == null ? "—" : run.w2_floor.toPrecision(3)} (weights counted from the data), data units`),
  ].join("");
}

function draw(id) {
  const run = RUNS[id], idx = run.steps.map(s => s.seq), word = rowWord(run), cfg = {responsive: true, displaylogo: false, displayModeBar: "hover"};
  Plotly.newPlot(`nll${id}`, [{x: idx, y: run.steps.map(s => s.nll / run.dim), mode: "lines", type: "scatter", name: "−ℓ/(N·d)",
    line: {width: 1.6, color: css("--nll")}, hovertemplate: `${word} %{x}<br>−ℓ/(N·d) %{y:.5f}<extra></extra>`},
    evalTrace(run)], layout(false, "−ℓ / (N·d)", word), cfg);
  const floor = run.sigma ? run.sigma * run.sigma : null;
  Plotly.newPlot(`t${id}`, [{x: idx, y: run.steps.map(s => s.t), mode: "lines", type: "scatter", name: "t",
    line: {width: 1.6, color: css("--temp")}, fill: "tozeroy", fillcolor: css("--temp") + "14",
    customdata: run.steps.map(s => floor ? Math.log10(s.t / floor) : null),
    hovertemplate: floor ? `${word} %{x}<br>t %{y:.4g}<br>%{customdata:.1f} decades above σ²<extra></extra>`
                         : `${word} %{x}<br>t %{y:.4g}<extra></extra>`}],
    {...layout(true, "t", word), showlegend: false,
     shapes: floor ? [{type: "line", xref: "paper", x0: 0, x1: 1, y0: floor, y1: floor,
       line: {color: css("--muted"), width: 1, dash: "dash"}}] : [],
     annotations: floor ? [{xref: "paper", x: 1, xanchor: "right", y: Math.log10(floor), yanchor: "bottom",
       text: "σ², the noise floor", showarrow: false, font: {size: 11, color: css("--muted")}}] : []}, cfg);
  Plotly.newPlot(`alive${id}`, [...Array(run.levels).keys()].map(l => ({x: idx, y: run.steps.map(s => s.alive[l]),
    mode: "lines", type: "scatter", name: `level ${l}`, line: {shape: "hv", width: 2, color: LEVEL_COLORS[l % LEVEL_COLORS.length]},
    hovertemplate: `level ${l}: %{y} alive<extra></extra>`})), layout(false, "atoms", word), cfg);
  tiles(id);
}

function append(id, steps) {
  const run = RUNS[id], idx = steps.map(s => s.seq);
  run.steps.push(...steps);
  if (steps.length) {
    Plotly.extendTraces(`nll${id}`, {x: [idx], y: [steps.map(s => s.nll / run.dim)]}, [0]);
    const floor = run.sigma ? run.sigma * run.sigma : null;
    Plotly.extendTraces(`t${id}`, {x: [idx], y: [steps.map(s => s.t)],
      customdata: [steps.map(s => floor ? Math.log10(s.t / floor) : null)]}, [0]);
    Plotly.extendTraces(`alive${id}`, {x: Array(run.levels).fill(idx), y: [...Array(run.levels).keys()].map(l => steps.map(s => s.alive[l]))},
      [...Array(run.levels).keys()]);
  }
  const ev = evalSeries(run);
  Plotly.restyle(`nll${id}`, {x: [ev.x], y: [ev.y]}, [1]);
  tiles(id);
}

async function poll(id) {
  const run = RUNS[id];
  if (["done", "failed", "stopped"].includes(run.status)) return;
  const after = run.steps.length ? run.steps[run.steps.length - 1].seq : -1;
  const [exp, steps] = await Promise.all([
    (await fetch(`/api/run/${id}`)).json(),
    (await fetch(`/api/steps/${id}?after=${after}`)).json()]);
  run.elapsed = exp.elapsed;
  append(id, steps);
  dynPoll(id);
  if (exp.status !== run.status) {
    run.status = exp.status;
    document.querySelectorAll(".status").forEach(el => { el.textContent = exp.status; el.className = `status status-${exp.status}`; });
  }
}

async function del(id, name, back) {
  if (!confirm(`Delete run ${id} (${name}) and all its logs and snapshots?`)) return;
  const r = await fetch(`/api/delete/${id}`, {method: "POST"});
  if (!r.ok) { alert(`delete failed: ${r.status}`); return; }
  if (back) location.href = back; else pollIndex();
}

// ---- the index: click a header to sort; newest first until then; the order survives the refresh
let SORT = {key: "added", dir: "desc"};
// ---- and pages of PAGE.size runs (0: all) over the sorted order; the size is remembered per browser.
// A live page (the server) sorts and pages in the database: the table it sends is the page itself,
// with its total on the wrapper; a static page sorts and pages the rows it embeds.
let SERVER_PAGING = false;
let TABLE_REQUEST = 0;   // the latest /api/table request: an older answer arriving late is dropped
const PAGE_SIZES = [25, 50, 100, 0];
let PAGE = {n: 1, size: (() => {   // a remembered size, else 25 (nothing stored is null, not 0 = all)
  try { const s = localStorage.getItem("cascade.pageSize"), v = Number(s); return s !== null && PAGE_SIZES.includes(v) ? v : 25; } catch { return 25; }
})()};

function sortKey(td) {
  if (td.dataset.v !== undefined) return Number(td.dataset.v);
  const s = td.textContent.trim(), n = parseFloat(s);
  return s !== "" && !isNaN(n) ? n : s.toLowerCase();
}

function rowGroups(body) {   // a run row carries its error row along
  const groups = [];
  for (const tr of body.rows) tr.classList.contains("error") && groups.length ? groups[groups.length - 1].push(tr) : groups.push([tr]);
  return groups;
}

function applySort(root) {
  const table = root.querySelector("table.grid"); if (!table) { renderPager(0, 1, 0, 0); return; }
  const ths = [...table.querySelectorAll("thead th")], col = ths.findIndex(th => th.dataset.key === SORT.key);
  if (SERVER_PAGING) {   // already in order: mark the column, read the page off the wrapper
    ths.forEach(th => th.removeAttribute("data-dir")); if (col >= 0) ths[col].dataset.dir = SORT.dir;
    const w = root.querySelector(".table-wrap").dataset, total = Number(w.total), size = Number(w.size);
    PAGE.n = Number(w.page);
    const per = size > 0 ? size : Math.max(total, 1), lo = (PAGE.n - 1) * per;
    renderPager(total, Math.max(1, Math.ceil(total / per)), lo, Math.min(lo + per, total));
    return;
  }
  if (col >= 0) {
    ths.forEach(th => th.removeAttribute("data-dir")); ths[col].dataset.dir = SORT.dir;
    const body = table.tBodies[0], groups = rowGroups(body);
    const sign = SORT.dir === "asc" ? 1 : -1;
    groups.sort((a, b) => { const x = sortKey(a[0].cells[col]), y = sortKey(b[0].cells[col]);
      return (x === "" ? 1 : y === "" ? -1 : x < y ? -1 : x > y ? 1 : 0) * sign; });
    for (const g of groups) for (const tr of g) body.appendChild(tr);
  }
  applyPage(table);
}

function applyPage(table) {   // show only the current page's rows; the page is clamped to the runs there are
  const groups = rowGroups(table.tBodies[0]), total = groups.length;
  const size = PAGE.size > 0 ? PAGE.size : Math.max(total, 1), pages = Math.max(1, Math.ceil(total / size));
  PAGE.n = Math.min(Math.max(1, PAGE.n), pages);
  const lo = (PAGE.n - 1) * size, hi = Math.min(lo + size, total);
  groups.forEach((g, i) => { const show = i >= lo && i < hi; for (const tr of g) tr.style.display = show ? "" : "none"; });
  renderPager(total, pages, lo, hi);
}

function renderPager(total, pages, lo, hi) {
  const button = (label, n, disabled, cur, tip) =>
    `<button data-page="${n}"${cur ? ' class="cur" aria-current="page"' : ""}${disabled ? " disabled" : ""}${tip ? ` title="${tip}"` : ""}>${label}</button>`;
  const shown = [];   // first, last and two either side of the current page, gaps as …
  for (let p = 1; p <= pages; p++) if (p === 1 || p === pages || Math.abs(p - PAGE.n) <= 2) shown.push(p);
  const nums = []; let prev = 0;
  for (const p of shown) { if (p - prev > 1) nums.push("<span class='gap'>…</span>"); nums.push(button(p, p, false, p === PAGE.n)); prev = p; }
  const sizes = PAGE_SIZES.map(v => `<option value="${v}"${v === PAGE.size ? " selected" : ""}>${v || "all"}</option>`).join("");
  const html = total === 0 ? "" :
    `<span class="range">${lo + 1}–${hi} of ${total}</span>`
    + (pages > 1 ? button("‹", PAGE.n - 1, PAGE.n <= 1, false, "previous page") + nums.join("") + button("›", PAGE.n + 1, PAGE.n >= pages, false, "next page") : "")
    + `<label>per page <select class="page-size">${sizes}</select></label>`;
  document.querySelectorAll(".pager").forEach(el => { el.innerHTML = html; });
  renderLayoutReset();
}

function indexTable() { return document.querySelector("#table table.grid"); }

// ---- the column layout: order and widths, dragged in the header; kept in the database on a live
// page (POST /api/layout, embedded as LAYOUT when the page is served), in this browser on a static one
let LAYOUT = {order: [], widths: {}};
const LAYOUT_STORE = "cascade.indexColumns";
function loadStaticLayout() {
  try { const v = JSON.parse(localStorage.getItem(LAYOUT_STORE) || "null"); if (v) LAYOUT = v; } catch {}
}
function saveLayout() {
  if (SERVER_PAGING) fetch("/api/layout", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(LAYOUT)});
  else try { localStorage.setItem(LAYOUT_STORE, JSON.stringify(LAYOUT)); } catch {}
}
function layoutIsDefault() { return !LAYOUT.order.length && !Object.keys(LAYOUT.widths).length; }

function wantedOrder(cols) {   // the saved order over the columns present; new ones after their default neighbour
  const order = LAYOUT.order.filter(c => cols.includes(c));
  cols.forEach((c, i) => { if (!order.includes(c)) { const prev = cols.slice(0, i).reverse().find(p => order.includes(p));
    order.splice(prev === undefined ? 0 : order.indexOf(prev) + 1, 0, c); } });
  return order;
}

function applyLayout(table) {
  if (!table) return;
  const ths = [...table.tHead.rows[0].cells], cols = ths.map(th => th.dataset.col), order = wantedOrder(cols);
  if (order.some((c, i) => c !== cols[i])) {
    const at = Object.fromEntries(cols.map((c, i) => [c, i]));
    for (const tr of [table.tHead.rows[0], ...table.tBodies[0].rows]) {
      if (tr.classList.contains("error")) continue;
      const cells = [...tr.cells]; if (cells.length !== cols.length) continue;
      for (const c of order) tr.appendChild(cells[at[c]]);
    }
  }
  for (const th of table.tHead.rows[0].cells) th.draggable = true;
  if (!Object.keys(LAYOUT.widths).length) { table.classList.remove("fixed"); table.style.width = ""; for (const th of table.tHead.rows[0].cells) th.style.width = ""; return; }
  fixWidths(table);
}

function fixWidths(table) {   // a fixed layout: saved widths, the natural width (measured once) elsewhere
  const ths = [...table.tHead.rows[0].cells];
  if (!table.classList.contains("fixed")) ths.forEach(th => { th.dataset.natural = th.offsetWidth; });
  table.classList.add("fixed");
  let total = 0;
  for (const th of ths) { const w = LAYOUT.widths[th.dataset.col] ?? Number(th.dataset.natural || th.offsetWidth); th.style.width = `${w}px`; total += w; }
  table.style.width = `${total}px`;
}

let RESIZE = null, DRAG_COL = null;
document.addEventListener("mousedown", e => {
  const handle = e.target.closest("#table .col-resize"); if (!handle) return;
  e.preventDefault(); e.stopPropagation();
  const th = handle.parentElement, table = th.closest("table");
  fixWidths(table);
  RESIZE = {th, table, x: e.clientX, w: th.offsetWidth}; handle.classList.add("active");
});
document.addEventListener("mousemove", e => {
  if (!RESIZE) return;
  const w = Math.max(36, Math.round(RESIZE.w + e.clientX - RESIZE.x));
  LAYOUT.widths[RESIZE.th.dataset.col] = w; fixWidths(RESIZE.table);
});
document.addEventListener("mouseup", () => {
  if (!RESIZE) return;
  RESIZE.th.querySelector(".col-resize").classList.remove("active");
  RESIZE = null; saveLayout(); renderLayoutReset();
  window.__resizedAt = Date.now();   // the click that ends a resize must not sort
});

document.addEventListener("dragstart", e => {
  const th = e.target.closest?.("#table th[data-col]");
  if (!th || RESIZE) return;
  DRAG_COL = th.dataset.col; th.classList.add("dragging");
  e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", DRAG_COL);
});
function clearDrop() { document.querySelectorAll("#table th.drop-before, #table th.drop-after").forEach(t => t.classList.remove("drop-before", "drop-after")); }
document.addEventListener("dragover", e => {
  if (DRAG_COL) {   // near the table's left or right edge, scroll it: a column can travel the whole width
    const wrap = document.querySelector("#table .table-wrap");
    if (wrap) { const r = wrap.getBoundingClientRect(), edge = 80;   // faster the nearer the edge
      const step = d => Math.round(12 + 60 * Math.max(0, 1 - d / edge));
      if (e.clientX < r.left + edge) wrap.scrollLeft -= step(e.clientX - r.left);
      else if (e.clientX > r.right - edge) wrap.scrollLeft += step(r.right - e.clientX); }
  }
  const th = e.target.closest?.("#table th[data-col]"); if (!th || !DRAG_COL) return;
  e.preventDefault(); clearDrop();
  const r = th.getBoundingClientRect(); th.classList.add(e.clientX < r.left + r.width / 2 ? "drop-before" : "drop-after");
});
document.addEventListener("drop", e => {
  const th = e.target.closest?.("#table th[data-col]"); if (!th || !DRAG_COL) return;
  e.preventDefault();
  const table = th.closest("table"), cols = [...table.tHead.rows[0].cells].map(t => t.dataset.col);
  const after = th.classList.contains("drop-after"), order = cols.filter(c => c !== DRAG_COL);
  if (th.dataset.col !== DRAG_COL) order.splice(order.indexOf(th.dataset.col) + (after ? 1 : 0), 0, DRAG_COL);
  LAYOUT.order = order.length === cols.length ? order : cols;
  clearDrop(); applyLayout(table); saveLayout(); renderLayoutReset();
});
document.addEventListener("dragend", () => { clearDrop(); DRAG_COL = null; document.querySelectorAll("#table th.dragging").forEach(t => t.classList.remove("dragging")); });

function renderLayoutReset() {   // a 'reset columns' button in the top pager while the layout differs from the default
  const pager = document.querySelector(".pager.top"); if (!pager) return;
  let b = pager.querySelector(".reset-cols");
  if (layoutIsDefault()) { if (b) b.remove(); return; }
  if (!b) { b = document.createElement("button"); b.className = "reset-cols"; b.textContent = "reset columns"; b.title = "back to the default column order and widths";
    const label = pager.querySelector("label"); label ? pager.insertBefore(b, label) : pager.appendChild(b); }
}
document.addEventListener("click", e => {
  if (!e.target.closest(".pager .reset-cols")) return;
  LAYOUT = {order: [], widths: {}}; saveLayout();
  if (SERVER_PAGING) pollIndex(); else location.reload();
});

document.addEventListener("click", e => {
  const page = e.target.closest(".pager button[data-page]");
  if (page && !page.disabled) {
    PAGE.n = Number(page.dataset.page);
    if (SERVER_PAGING) pollIndex(); else { const t = indexTable(); if (t) applyPage(t); }
    if (page.closest(".pager.bottom")) document.getElementById("table").scrollIntoView({block: "start"});
    return;
  }
  const th = e.target.closest("#table th[data-key]"); if (!th) return;
  if (e.target.closest(".col-resize") || Date.now() - (window.__resizedAt || 0) < 300) return;
  SORT = {key: th.dataset.key, dir: SORT.key === th.dataset.key && SORT.dir === "desc" ? "asc" : "desc"};
  PAGE.n = 1;   // a new order starts at its first page
  if (SERVER_PAGING) pollIndex(); else applySort(document.getElementById("table"));
});
document.addEventListener("change", e => {
  if (!e.target.matches(".pager .page-size")) return;
  PAGE.size = Number(e.target.value); PAGE.n = 1;
  try { localStorage.setItem("cascade.pageSize", String(PAGE.size)); } catch {}
  if (SERVER_PAGING) pollIndex(); else { const t = indexTable(); if (t) applyPage(t); }
});
document.addEventListener("DOMContentLoaded", () => {
  const t = document.getElementById("table"); if (!t) return;
  if (!SERVER_PAGING) loadStaticLayout();
  applyLayout(indexTable()); applySort(t);
});

async function pollIndex() {
  const request = ++TABLE_REQUEST;
  const query = new URLSearchParams({sort: SORT.key, dir: SORT.dir, page: PAGE.n, size: PAGE.size});
  const html = await (await fetch(`/api/table?${query}`)).text();
  if (request !== TABLE_REQUEST) return;   // a newer request (a click) has been sent since
  const root = document.getElementById("table"), wrap = root.querySelector(".table-wrap");
  const open = [...root.querySelectorAll("details[open][data-id]")].map(d => d.dataset.id);   // keep them open
  const left = wrap ? wrap.scrollLeft : 0;   // the refresh replaces the table: keep where it was scrolled to
  root.innerHTML = html; applyLayout(indexTable()); applySort(root); restorePicks();
  for (const id of open) root.querySelector(`details[data-id="${CSS.escape(id)}"]`)?.setAttribute("open", "");
  const fresh = root.querySelector(".table-wrap"); if (fresh) fresh.scrollLeft = left;
}

// ---- the dynamics: the fit as a tree of prefixes over the data and the truth's endpoints, one frame per kept point
const DYN = {};   // id → {scene, all, stride0, stride, frames, k, timer, range}
const NODE_SIZE = [7, 5, 4, 3, 3, 3];
const STRIDES = [1, 2, 5, 10, 20, 50, 100];

function project(basis, p) { let x = 0, y = 0; for (let i = 0; i < p.length; i++) { x += p[i] * basis[i][0]; y += p[i] * basis[i][1]; } return [x, y]; }
// an increment's translation part: the atom itself, or (θ, u) → u for rigid motions
function incr(S, a) { return S.group === "se2" ? a.slice(1) : a; }

// the tree: level l's nodes are every alive prefix of depth l + 1, with its parent's position and the product weight;
// a rigid increment is applied in the parent's frame (its translation rotated by the parent's angle) and turns the subtree
// a level of more than MAX_NODES prefixes keeps its heaviest MAX_NODES (a 100³ truth has 10⁶ endpoints): each parent
// spawns only its heaviest ⌈MAX_NODES / parents⌉ children, then the level is trimmed by weight; `total` keeps the full count
const MAX_NODES = 20000;
function maxOf(xs, floor = -Infinity) { let m = floor; for (const x of xs) if (x > m) m = x; return m; }
function minOf(xs) { let m = Infinity; for (const x of xs) if (x < m) m = x; return m; }
function tree(levels, scales, basis, group) {
  let parents = [{p: Array(basis.length).fill(0), phi: 0, w: 1, xy: [0, 0]}], out = [], total = 1;
  levels.forEach((lev, l) => {
    const nodes = [], order = lev.w.map((w, j) => j).filter(j => lev.w[j] > 0).sort((a, b) => lev.w[b] - lev.w[a]);
    total *= order.length;
    const per = Math.max(1, Math.ceil(MAX_NODES / Math.max(1, parents.length)));
    for (const par of parents) order.slice(0, per).forEach(j => {
      const w = lev.w[j];
      let p, phi = 0;
      if (group === "se2") {
        const [th, ux, uy] = lev.a[j], c = Math.cos(par.phi), s = Math.sin(par.phi);
        p = [par.p[0] + scales[l] * (c * ux - s * uy), par.p[1] + scales[l] * (s * ux + c * uy)];
        phi = par.phi + th;
      } else p = par.p.map((v, i) => v + scales[l] * lev.a[j][i]);
      nodes.push({p, phi, w: par.w * w, xy: project(basis, p), par: par.xy, slot: j});
    });
    const kept = nodes.length > MAX_NODES ? nodes.sort((a, b) => b.w - a.w).slice(0, MAX_NODES) : nodes;
    kept.total = total; out.push(kept); parents = kept;
  });
  return out;
}

// affine rules: the server sends each tree (`tree`, the maps applied along every path) — composing atoms as
// translations, as `tree` does, would be wrong for them
function unpackTree(T) {   // the server's columns → per level the nodes {xy, par, w, slot}, once per tree
  if (!T.levels) return T;
  if (!T.nodes) {
    let above = [T.start];
    T.nodes = T.levels.map(L => {
      const nodes = L.p.map((p, i) => ({xy: [L.xy[2 * i], L.xy[2 * i + 1]], par: above[p], w: L.w[i], slot: L.s[i]}));
      above = nodes.map(n => n.xy);
      return nodes;
    });
  }
  return T.nodes;
}
function truthTree(S) { return S.tree ? unpackTree(S.tree) : tree(S.truth, S.scales, S.basis, S.group); }
function fitTree(S, f) { return f.tree ? unpackTree(f.tree) : tree(f.levels, S.scales, S.basis, S.group); }
function lastOf(xs) { return xs[xs.length - 1]; }

function shownOf(nodes) { return nodes.total > nodes.length ? ` (heaviest ${nodes.length} of ${nodes.total})` : ""; }

function newbornSlots(f, prev, l) {   // slots alive now and dead in the previous shown frame
  if (!prev) return new Set();
  return new Set(f.levels[l].w.map((w, j) => (w > 0 && !(prev.levels[l].w[j] > 0)) ? j : -1).filter(j => j >= 0));
}

function ring(nodes, extra = {}) {
  return {...extra, x: nodes.map(n => n[0]), y: nodes.map(n => n[1]), mode: "markers", type: "scatter", name: "newborn", showlegend: false,
    marker: {color: css("--good"), symbol: "diamond-open", size: 22, line: {width: 2}}, hoverinfo: "skip"};
}

// per level: every level in its own plane (the top two principal directions of the truth's atoms at that level, sent
// as `o` by the server; the global view plane when there is none), a grid of square panels — or one level, large.
// Each fit atom is joined to its nearest truth atom; `e` is that distance in the full space, in units of the level's
// truth separation: the plane is a picture, `e` the measurement (> 1/2: closer to no truth atom than to a neighbour's gap)
const FAR = 0.5;
// the weights of the points of one picture (the atoms of a level, the states after a level, the endpoints): a point
// is negligible when the points heavier than it hold all but NEGLIGIBLE of the mass already, and it is drawn when it
// is among the heaviest that hold the part `keep` of the mass (1: every point).  Points of one weight fall together.
const NEGLIGIBLE = 0.01;
const SPAN = Math.log(1000);   // a point a thousand times lighter than the heaviest is drawn at the smallest size
function weighed(ws, keep) {
  const order = ws.map((_, i) => i).sort((a, b) => ws[b] - ws[a]), n = ws.length, rank = new Array(n);
  let total = 0; for (const w of ws) total += w;
  const cutAt = part => { let cum = 0; for (const i of order) { cum += ws[i]; if (cum >= part * total * (1 - 1e-9)) return ws[i]; } return 0; };
  order.forEach((i, r) => { rank[i] = r + 1; });
  const least = cutAt(1 - NEGLIGIBLE), shown = keep >= 1 ? 0 : cutAt(keep);
  const negligible = ws.map(w => w < least);
  return {n, total: total || 1, wmax: n ? ws[order[0]] : 1, rank, negligible, kept: ws.map(w => w >= shown),
    carrying: Math.max(1, negligible.filter(b => !b).length)};
}
function sizeOf(w, wmax, small, large) { return Math.max(small, large + (large - small) * Math.log(w / wmax) / SPAN); }
function largest(n, most) { return Math.min(most, Math.max(3, 140 / Math.sqrt(Math.max(n, 1)))); }   // many points: smaller ones
function weightText(w, W, i) {   // what the weight of a point means among the points of its picture
  // an equal share: the mass split evenly among the points that carry weight (the negligible ones left out)
  const share = w * W.carrying / W.total, rel = w / W.wmax, above = Math.log(share);
  return `w ${fmtW(w)} · ${fmtW(share)} × an equal share (1/${W.carrying})` +
    `<br>logit ${w > 0 ? (above >= 0 ? "+" : "−") + Math.abs(above).toFixed(2) : "−∞"} against an equal share` +
    ` · ${w > 0 ? Math.log(w).toFixed(2) : "−∞"} as it is` +
    `<br>${rel >= 0.995 ? "the heaviest" : fmtW(rel) + " × the heaviest"} · rank ${W.rank[i]} of ${W.n}${W.negligible[i] ? " · negligible" : ""}`;
}
// the two traces of a set of fit points: the negligible ones under, small and half transparent; the others nearly
// opaque, their size linear in the logit
function weightTraces(base, xy, ws, W, color, small, large, hover, names) {
  const out = [], idx = neg => ws.map((_, i) => i).filter(i => W.kept[i] && W.negligible[i] === neg);
  const light = idx(true), heavy = idx(false);
  if (light.length) out.push({...base, x: light.map(i => xy[i][0]), y: light.map(i => xy[i][1]), mode: "markers", type: "scatter",
    name: names.light, legendgroup: names.group + "-light", showlegend: names.showLight,
    marker: {color, size: Math.max(2, 0.7 * small), opacity: 0.3, line: {width: 0}},
    hovertext: light.map(i => hover[i]), hoverinfo: "text"});
  out.push({...base, x: heavy.map(i => xy[i][0]), y: heavy.map(i => xy[i][1]), mode: "markers", type: "scatter",
    name: names.heavy, legendgroup: names.group, showlegend: names.show,
    marker: {color, size: heavy.map(i => sizeOf(ws[i], names.wmax ?? W.wmax, small, large)), opacity: 0.92, line: {color: css("--surface"), width: names.line ?? 0.5}},
    hovertext: heavy.map(i => hover[i]), hoverinfo: "text"});
  out.heavy = heavy;
  return out;
}
function fmtW(w) { return w === 0 ? "0" : w >= 0.001 && w < 1000 ? w.toPrecision(3) : w.toExponential(1); }
function tint(hex, share) {   // the colour mixed with the page's surface: share 0 is the colour, 1 the surface
  const rgb = c => { const m = /^#?([0-9a-f]{6})$/i.exec(c.trim()); return m ? [0, 2, 4].map(i => parseInt(m[1].slice(i, i + 2), 16)) : null; };
  const a = rgb(hex), b = rgb(css("--surface")) || [255, 255, 255]; if (!a) return hex;
  return "#" + a.map((v, i) => Math.round(v + share * (b[i] - v)).toString(16).padStart(2, "0")).join("");
}
function own(S, lev, j) { return lev.o ? lev.o[j] : project(S.basis, incr(S, lev.a[j])); }
function shownLevels(D) { const n = D.levelRanges.length; return D.focus === "all" ? [...Array(n).keys()] : [Number(D.focus)]; }

function levelStats(lev) {   // alive count, the worst error of the alive atoms and (affine rules) of their linear parts
  const e = lev.e ? lev.e.filter((v, j) => lev.w[j] > 0 && v != null) : [], alive = lev.w.filter(w => w > 0).length;
  const eA = lev.eA ? lev.eA.filter((v, j) => lev.w[j] > 0 && v != null) : [];
  const sorted = [...e].sort((a, b) => a - b);
  return {alive, worst: sorted.length ? sorted[sorted.length - 1] : null, far: e.filter(v => v > FAR).length,
    worstA: eA.length ? maxOf(eA) : null};
}

// affine rules: each rule's fan, segments from its mean displacement to its displacement at each of the truth's incoming
// states (`fan`, in the level's plane) — the part of A the data see; identical rules have identical fans
function fanTrace(fans, centre, js, ax, color, width, dash, name, first) {   // centre(j): the rule's own point, b̄
  const x = [], y = [];
  for (const j of js) { const f = fans[j]; if (!f || f.length < 2) continue;
    const c = centre(j);
    for (const q of f) { x.push(c[0], q[0], null); y.push(c[1], q[1], null); } }
  return x.length ? {...ax, x, y, mode: "lines", type: "scatter", name, legendgroup: name, showlegend: first, hoverinfo: "skip",
    line: {color, width, dash}, opacity: 0.75} : null;
}

function levelTraces(id, k) {
  const D = DYN[id], S = D.scene, f = D.frames[k], prev = D.frames[k - 1], traces = [], shown = shownLevels(D);
  shown.forEach((l, p) => {
    const lev = f.levels[l]; if (!lev) return;
    const ax = p ? {xaxis: `x${p + 1}`, yaxis: `y${p + 1}`} : {}, color = LEVEL_COLORS[l % LEVEL_COLORS.length];
    const T = S.truth[l], first = p === 0;
    const alive = lev.w.map((w, j) => w > 0 ? j : -1).filter(j => j >= 0);
    const pts = alive.map(j => own(S, lev, j)), ws = alive.map(j => lev.w[j]), wmax = maxOf(ws, 1e-300);
    const W = weighed(ws, D.keep), light = W.negligible;
    if (T) {   // the match segments under everything: fit atom → its nearest truth atom
      const tp = T.w.map((_, j) => own(S, T, j));
      {   // only the atoms with a load that have a truth atom within FAR of a separation are joined to it
        const x = [], y = [];
        alive.forEach((j, i) => { const n = lev.n ? lev.n[j] : -1, e = lev.e ? lev.e[j] : null;
          if (!light[i] && W.kept[i] && n >= 0 && e != null && e <= FAR) { x.push(pts[i][0], tp[n][0], null); y.push(pts[i][1], tp[n][1], null); } });
        if (x.length) traces.push({...ax, x, y, mode: "lines", type: "scatter", showlegend: false, hoverinfo: "skip",
          line: {color: css("--faint"), width: 1}});
      }
      if (T.fan) { const tr = fanTrace(T.fan, j => tp[j], T.w.map((w, j) => w > 0 ? j : -1).filter(j => j >= 0), ax, css("--muted"), 2.2, "solid", "truth A on its states", first); if (tr) traces.push(tr); }
      const twmax = Math.max(maxOf(T.w, 1e-300), W.wmax);   // one size rule for the truth's atoms and the fit's
      traces.push({...ax, x: tp.map(q => q[0]), y: tp.map(q => q[1]), mode: "markers", type: "scatter", name: "truth atoms", legendgroup: "truth", showlegend: first,
        marker: {color: css("--muted"), symbol: "circle-open", size: T.w.map(w => sizeOf(w, twmax, 4.5, 9)), line: {width: 1}},
        text: T.w.map((w, j) => `level ${l} truth #${j} · w ${fmtW(w)} · logit ${Math.log(w).toFixed(2)}`), hoverinfo: "text"});
    }
    if (lev.fan) { const tr = fanTrace(lev.fan, j => own(S, lev, j), alive, ax, color, 1.2, "dot", "fit A on the truth's states", first); if (tr) traces.push(tr); }
    const n = RUNS[id] ? RUNS[id].n : null;
    const hover = alive.map((j, i) => `level ${l} · slot ${j}<br>${weightText(ws[i], W, i)}` +
        (n ? `<br>N·w ${fmtW(n * ws[i])}` : "") +
        (lev.e && lev.e[j] != null ? `<br>nearest truth #${lev.n[j]} at ${lev.e[j].toFixed(3)} × separation` : "") +
        (lev.eA && lev.eA[j] != null ? `<br>A on the truth's states: relative error ${lev.eA[j].toFixed(3)}` : ""));
    const drawn = weightTraces(ax, pts, ws, W, color, 4.5, 9, hover, {wmax: T ? Math.max(maxOf(T.w, 1e-300), W.wmax) : undefined, heavy: "fit atoms", light: `negligible (the lightest ${100 * NEGLIGIBLE}% of the mass)`,
      group: "fit", show: first, showLight: !traces.some(tr => tr.legendgroup === "fit-light"), line: 0.6});
    const heavy = drawn.heavy, main = drawn[drawn.length - 1];
    if (heavy.length <= (shown.length === 1 ? 40 : 14)) Object.assign(main, {mode: "markers+text",
      text: heavy.map(i => `${fmtW(ws[i])} · ${Math.log(ws[i]).toFixed(1)}`), textposition: "top center", textfont: {size: 9, color: css("--muted")}});
    drawn.forEach(tr => traces.push(tr));
    const born = newbornSlots(f, prev, l), nb = pts.filter((_, i) => born.has(alive[i]));
    if (nb.length) traces.push(ring(nb, ax));
  });
  return traces;
}

function dynTraces(id, k) {
  if (DYN[id].view === "levels") return levelTraces(id, k);
  const D = DYN[id], S = D.scene, f = D.frames[k], prev = D.frames[k - 1], endpointsOnly = D.view === "endpoints";
  const traces = [];
  if (S.data.length && D.showData) traces.push({x: S.data.map(p => project(S.basis, p)[0]), y: S.data.map(p => project(S.basis, p)[1]), mode: "markers", type: "scatter",
    name: "data", marker: {color: css("--muted"), size: 2.5, opacity: 0.5}, hoverinfo: "skip"});
  const levels = fitTree(S, f);
  // the endpoints view can stop at a level: the states both trees have reached after it (the last level: the endpoints)
  const cut = Math.max(0, Math.min(D.cut == null ? levels.length - 1 : D.cut, levels.length - 1));
  const what = cut < levels.length - 1 ? `states after level ${cut}` : "endpoints";
  // the truth's points and the fit's points they are drawn beside (the same level) are sized by one rule: the same
  // heaviest weight, the same largest size, set by how many points carry weight in the fuller of the two
  const beside = endpointsOnly ? cut : levels.length - 1, most = endpointsOnly ? 5 : NODE_SIZE[Math.min(beside, NODE_SIZE.length - 1)] + 2;
  const FW = weighed(levels[beside].map(n => n.w), 1), scale = {wmax: FW.wmax, large: largest(FW.carrying, most)};
  if (S.truth.length) {
    const tt = truthTree(S), ends = endpointsOnly ? tt[Math.min(cut, tt.length - 1)] : lastOf(tt);
    const TW = weighed(ends.map(n => n.w), 1);
    scale.wmax = Math.max(FW.wmax, TW.wmax); scale.large = largest(Math.max(FW.carrying, TW.carrying), most);
    const tsize = ends.map(n => sizeOf(n.w, scale.wmax, 0.55 * scale.large, scale.large));
    // drawn filled and half transparent beside the fit's, so that where the two coincide both still show
    traces.push({x: ends.map(n => n.xy[0]), y: ends.map(n => n.xy[1]), mode: "markers", type: "scatter",
      name: `truth ${endpointsOnly ? what : "endpoints"} · ${ends.length}${shownOf(ends)}`,
      marker: endpointsOnly
        ? {color: css("--good"), symbol: "circle", size: tsize, opacity: 0.45, line: {width: 0.5, color: css("--good")}}
        : {color: css("--muted"), symbol: "circle-open", size: tsize, line: {width: 1, color: css("--muted")}, opacity: 0.9},
      text: ends.map((n, i) => `truth · ${endpointsOnly ? what : "endpoint"}<br>${weightText(n.w, TW, i)}`), hoverinfo: "text"});
  }
  levels.forEach((nodes, l) => {
    const color = LEVEL_COLORS[l % LEVEL_COLORS.length];
    if (endpointsOnly && l !== cut) return;
    const ws = nodes.map(n => n.w), W = weighed(ws, D.keep);
    if (l > 0 && !endpointsOnly) {
      const x = [], y = [];
      nodes.forEach((n, i) => { if (W.kept[i] && !W.negligible[i]) { x.push(n.par[0], n.xy[0], null); y.push(n.par[1], n.xy[1], null); } });
      traces.push({x, y, mode: "lines", type: "scatter", name: `level ${l} edges`, showlegend: false, hoverinfo: "skip",
        line: {color, width: Math.max(0.6, 1.8 - 0.5 * l)}, opacity: 0.55});
    }
    const shownCount = W.kept.filter(b => b).length;
    const large = l === beside ? scale.large : largest(W.carrying, NODE_SIZE[Math.min(l, NODE_SIZE.length - 1)] + 2);
    const title = (endpointsOnly ? `fit ${what}` : `level ${l}`) + ` · ${shownCount}${shownCount < nodes.length ? ` of ${nodes.length}` : ""}` + shownOf(nodes);
    const hover = nodes.map((n, i) => `fit · ${endpointsOnly ? what : `level ${l}`} · slot ${n.slot}<br>${weightText(n.w, W, i)}`);
    weightTraces({}, nodes.map(n => n.xy), ws, W, endpointsOnly ? css("--accent") : color, 0.55 * large, large, hover,
      {heavy: title, light: `negligible (the lightest ${100 * NEGLIGIBLE}% of the mass)`, group: `fit${l}`, show: true, wmax: l === beside ? scale.wmax : undefined,
       showLight: !traces.some(tr => (tr.legendgroup || "").endsWith("-light")), line: endpointsOnly ? 0 : (l === 0 ? 1.5 : 0.5)}).forEach(tr => traces.push(tr));
    const born = newbornSlots(f, prev, l), nb = nodes.filter(n => born.has(n.slot));
    if (nb.length && !endpointsOnly) traces.push(ring(nb.map(n => n.xy)));
  });
  return traces;
}

function dynRange(id) {
  const D = DYN[id], S = D.scene, pts = S.data.map(p => project(S.basis, p));
  if (S.truth.length) for (const n of lastOf(truthTree(S))) pts.push(n.xy);
  if (!pts.length && D.frames.length) for (const n of lastOf(fitTree(S, lastOf(D.frames)))) pts.push(n.xy);
  if (!pts.length) return {x: [-1, 1], y: [-1, 1]};
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const lo = Math.min(minOf(xs), minOf(ys)), hi = Math.max(maxOf(xs), maxOf(ys)), m = 0.08 * (hi - lo || 1);
  return {x: [lo - m, hi + m], y: [lo - m, hi + m]};
}

function levelRanges(id) {   // per level: the truth's atoms and every loaded frame's alive atoms in its plane, square
  const D = DYN[id], S = D.scene, n = D.all.length ? D.all[0].levels.length : S.levels, out = [];
  for (let l = 0; l < n; l++) {
    const T = S.truth[l], pts = T ? T.w.map((_, j) => own(S, T, j)) : [];
    if (T && T.fan) T.fan.forEach(f => f.forEach(q => pts.push(q)));   // the truth's fans set the panel, the fit's may overflow it
    for (const f of D.all) { const lev = f.levels[l]; if (lev) lev.w.forEach((w, j) => { if (w > 0) pts.push(own(S, lev, j)); }); }
    if (!pts.length) { out.push({x: [-1, 1], y: [-1, 1]}); continue; }
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const cx = (minOf(xs) + maxOf(xs)) / 2, cy = (minOf(ys) + maxOf(ys)) / 2;
    const h = 0.58 * Math.max(maxOf(xs) - minOf(xs), maxOf(ys) - minOf(ys), 1e-9);
    out.push({x: [cx - h, cx + h], y: [cy - h, cy + h]});
  }
  return out;
}

const PANEL_MIN = 230;   // px: the smallest a level's panel gets before the grid wraps
function levelGrid(id) {   // columns, rows and the figure height for the shown levels at the card's width
  const D = DYN[id], n = shownLevels(D).length, width = document.getElementById(`dyn${id}`).clientWidth || 900;
  const cols = n === 1 ? 1 : Math.max(1, Math.min(n, Math.floor(width / PANEL_MIN)));
  const rows = Math.ceil(n / cols), gx = cols > 1 ? 0.04 : 0, gy = rows > 1 ? 0.03 : 0;
  const w = (1 - gx * (cols - 1)) / cols, inner = width - 40;   // the plot area's width: the margins off
  const side = n === 1 ? Math.min(inner, 640) : w * inner;      // one panel's axes, square
  // a cell is the axes plus a title band above and a note band below (BAND of the cell each)
  const cell = side / (1 - 2 * BAND), height = Math.round((rows * cell) / (1 - gy * (rows - 1)) + 54);
  return {cols, rows, gx, gy, w, height};
}
const BAND = 0.12;

function dynLayout(id, k) {
  const D = DYN[id], L = layout(false, "");
  L.margin = {l: 40, r: 12, t: 22, b: 28}; L.uirevision = id + D.view + D.focus;
  if (D.view !== "levels") {
    const r = D.range;
    L.xaxis = {...L.xaxis, title: undefined, range: r.x, showgrid: true}; L.yaxis = {...L.yaxis, range: r.y, scaleanchor: "x", scaleratio: 1};
    return L;
  }
  const shown = shownLevels(D), f = D.frames[k], S = D.scene, {cols, rows, gx, gy, w, height} = levelGrid(id);
  const h = (1 - gy * (rows - 1)) / rows;
  L.height = height; L.margin = {l: 30, r: 10, t: 34, b: 20};
  L.legend = {...L.legend, y: 1 + 30 / height};
  L.annotations = [];
  shown.forEach((l, p) => {
    const c = p % cols, r = Math.floor(p / cols), left = c * (w + gx), top = 1 - r * (h + gy);
    const x = p ? `xaxis${p + 1}` : "xaxis", y = p ? `yaxis${p + 1}` : "yaxis", rg = D.levelRanges[l];
    const small = {...L.xaxis.tickfont, size: 9};
    L[x] = {...L.xaxis, title: undefined, range: rg.x, domain: [left, left + w], anchor: p ? `y${p + 1}` : "y", tickfont: small, nticks: 4};
    L[y] = {...L.yaxis, title: undefined, range: rg.y, domain: [top - h * (1 - BAND), top - h * BAND], scaleanchor: p ? `x${p + 1}` : "x", scaleratio: 1,
      anchor: p ? `x${p + 1}` : "x", tickfont: small, nticks: 4};
    const lev = f && f.levels[l], st = lev ? levelStats(lev) : null, T = S.truth[l];
    const count = st ? `${st.alive}${T ? "/" + T.w.filter(v => v > 0).length : ""}` : "";
    const worst = st && st.worst != null ? ` · worst ${st.worst < 0.01 ? st.worst.toExponential(0) : st.worst.toFixed(2)}` : "";
    const lightCount = lev ? weighed(lev.w.filter(w => w > 0), 1).negligible.filter(b => b).length : 0;
    const farTxt = (lightCount ? ` · ${lightCount} negl.` : "") +
      (st && st.worstA != null ? ` · A ${st.worstA < 0.01 ? st.worstA.toExponential(0) : st.worstA.toFixed(2)}` : "");
    L.annotations.push({text: `<b>level ${l}</b> · ${count}${worst}${farTxt}`, xref: "paper", yref: "paper", x: left, xanchor: "left",
      y: top - h * BAND, yanchor: "bottom", showarrow: false, font: {size: 12, color: LEVEL_COLORS[l % LEVEL_COLORS.length]}});
    const cover = T && T.cover != null ? `plane holds ${Math.round(100 * T.cover)}% of the truth's spread · ` : "";
    L.annotations.push({text: `${cover}scale ${Number(S.scales[l]).toPrecision(2)}`, xref: "paper", yref: "paper", x: left + w, xanchor: "right",
      y: top - h * (1 - BAND), yanchor: "top", showarrow: false, font: {size: 10, color: css("--faint")}});
  });
  return L;
}

function stepIndexAt(run, seq) {   // the last step of the last chunk at or before this event
  let idx = -1; run.steps.forEach((s, i) => { if (s.seq <= seq) idx = i; }); return idx;
}

function dynShow(id, k) {
  const D = DYN[id]; if (!D.frames.length) return;
  k = Math.max(0, Math.min(D.frames.length - 1, k)); D.k = k;
  const f = D.frames[k], run = RUNS[id], div = document.getElementById(`dyn${id}`);
  div.style.height = D.view === "levels" ? `${levelGrid(id).height}px` : "";
  Plotly.react(div, dynTraces(id, k), dynLayout(id, k), {responsive: true, displaylogo: false, displayModeBar: "hover"});
  const i = stepIndexAt(run, f.seq), st = i >= 0 ? run.steps[i] : null;
  const alive = f.levels.map(l => l.w.filter(w => w > 0).length).join(" · ");
  document.getElementById(`info${id}`).innerHTML =
    `frame <b>${k + 1}</b>/${D.frames.length} · ${f.final ? "final" : `${rowWord(run)} ${f.seq}`} · t <b>${fmtT(f.t)}</b>` +
    (st ? ` · −ℓ/(N·d) <b>${(st.nll / run.dim).toFixed(4)}</b>` : "") + ` · alive <b>${alive}</b>` + (f.born ? ` · <span style="color: var(--good)">birth</span>` : "");
  document.getElementById(`scrub${id}`).value = k;
  if (i >= 0 && document.getElementById(`nll${id}`).data)
    Plotly.relayout(`nll${id}`, {shapes: [{type: "line", x0: st.seq, x1: st.seq, y0: 0, y1: 1, yref: "paper", line: {color: css("--accent"), width: 1.2, dash: "dot"}}]});
}

function dynSubsample(id) {   // the shown frames: every (stride / stride0)-th of the loaded ones, births and the final point kept
  const D = DYN[id], m = Math.max(1, Math.round(D.stride / D.stride0));
  D.frames = D.all.filter((f, i) => i % m === 0 || f.born || f.final);
  const scrub = document.getElementById(`scrub${id}`); scrub.max = Math.max(0, D.frames.length - 1);
}

async function dynInit(id, scene, all, stride0, live) {
  const D = DYN[id] = {scene, all, stride0, stride: stride0, frames: [], k: 0, timer: null, live, view: "levels", focus: "all", showData: true, cut: null, keep: 1};
  const view = document.getElementById(`view${id}`), focus = document.getElementById(`focus${id}`);
  const cut = document.getElementById(`cut${id}`), data = document.getElementById(`data${id}`), dataBox = document.getElementById(`dataBox${id}`);
  const nLevels = all.length ? all[0].levels.length : scene.levels;
  focus.innerHTML = `<option value="all">all levels</option>` + [...Array(nLevels).keys()].map(l => `<option value="${l}">level ${l}</option>`).join("");
  cut.innerHTML = [...Array(nLevels).keys()].map(l => `<option value="${l}" ${l === nLevels - 1 ? "selected" : ""}>${l === nLevels - 1 ? "endpoints" : `cut after level ${l}`}</option>`).join("");
  const redraw = () => { Plotly.purge(document.getElementById(`dyn${id}`)); dynShow(id, D.k); };
  const controls = () => { focus.hidden = D.view !== "levels"; cut.hidden = D.view !== "endpoints"; dataBox.hidden = D.view === "levels" || !scene.data.length; };
  view.onchange = () => { D.view = view.value; controls(); redraw(); };
  focus.onchange = () => { D.focus = focus.value; redraw(); };
  cut.onchange = () => { D.cut = Number(cut.value); dynShow(id, D.k); };
  data.onchange = () => { D.showData = data.checked; dynShow(id, D.k); };
  const keep = document.getElementById(`keep${id}`);
  keep.onchange = () => { D.keep = Number(keep.value); dynShow(id, D.k); };
  view.value = D.view;
  controls();
  let resized = null;   // the grid's column count follows the card's width
  new ResizeObserver(() => { clearTimeout(resized); resized = setTimeout(() => { if (D.view === "levels") dynShow(id, D.k); }, 150); })
    .observe(document.getElementById(`dyn${id}`));
  const sel = document.getElementById(`stride${id}`);
  sel.innerHTML = STRIDES.filter(s => live || s >= stride0).map(s => `<option value="${s}" ${s === stride0 ? "selected" : ""}>every ${s === 1 ? "point" : s + "th"}</option>`).join("");
  sel.onchange = async () => {
    D.stride = Number(sel.value);
    if (live && D.stride < D.stride0) { D.all = await (await fetch(`/api/frames/${id}?stride=${D.stride}`)).json(); D.stride0 = D.stride; }
    dynSubsample(id); dynShow(id, D.frames.length - 1);
  };
  document.getElementById(`scrub${id}`).oninput = e => { dynPause(id); dynShow(id, Number(e.target.value)); };
  document.getElementById(`play${id}`).onclick = () => D.timer ? dynPause(id) : dynPlay(id);
  D.range = dynRange(id); D.range.fixed = scene.data.length > 0 || scene.truth.length > 0;   // without a scene the frame follows the fit
  D.levelRanges = levelRanges(id);
  dynSubsample(id); dynShow(id, D.frames.length - 1);
}

function dynPlay(id) {
  const D = DYN[id]; if (D.k >= D.frames.length - 1) D.k = -1;
  document.getElementById(`play${id}`).textContent = "❚❚";
  D.timer = setInterval(() => { if (D.k >= D.frames.length - 1) return dynPause(id); dynShow(id, D.k + 1); }, 90);
}

function dynPause(id) {
  const D = DYN[id]; if (D.timer) clearInterval(D.timer); D.timer = null;
  document.getElementById(`play${id}`).textContent = "▶";
}

async function dynLoad(id, stride) {   // live pages fetch the scene and the frames; static pages embed them
  const [scene, all] = await Promise.all([(await fetch(`/api/scene/${id}`)).json(), (await fetch(`/api/frames/${id}?stride=${stride}`)).json()]);
  await dynInit(id, scene, all, stride, true);
}

async function dynPoll(id) {   // new kept points of a running fit, appended; follow them if the scrubber is at the end
  const D = DYN[id]; if (!D || !D.live) return;
  const regular = D.all.filter(f => !f.final), after = regular.length ? regular[regular.length - 1].seq : -1;
  const more = await (await fetch(`/api/frames/${id}?stride=${D.stride0}&after=${after}`)).json();
  if (!more.length) return;
  const atEnd = D.k >= D.frames.length - 1;
  D.all = [...regular, ...more]; dynSubsample(id);
  if (!D.range.fixed) D.range = dynRange(id);
  D.levelRanges = levelRanges(id);
  if (atEnd && !D.timer) dynShow(id, D.frames.length - 1);
}

// redraw the figures in the other palette when the system theme flips
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { for (const id in RUNS) { draw(id); if (DYN[id]) dynShow(id, DYN[id].k); } });

// ---- runs → experiments: tick runs on the index, put them in an experiment (new or existing)
let EXPERIMENTS = [];            // [{slug, title}], embedded by the live index
const PICKED = new Set();        // the ticked run ids, kept across the table's refreshes
function restorePicks() {
  document.querySelectorAll("#table input.pick").forEach(b => { b.checked = PICKED.has(b.dataset.run); });
}
function renderPickBar() {
  const bar = document.getElementById("pickbar"); if (!bar) return;
  bar.hidden = PICKED.size === 0;
  if (bar.hidden) return;
  if (!bar.dataset.built) {
    bar.dataset.built = "1";
    bar.innerHTML = `<span class="count"></span><span>→</span>
      <select class="target"></select>
      <input class="new-slug" placeholder="new-slug" hidden>
      <input class="new-title" placeholder="title of the new experiment" hidden>
      <input class="label" placeholder="label (one run)">
      <button class="go">Add</button><button class="clear">Clear</button><span class="info msg"></span>`;
    bar.querySelector(".target").addEventListener("change", e => {
      const fresh = e.target.value === "__new__";
      bar.querySelector(".new-slug").hidden = !fresh; bar.querySelector(".new-title").hidden = !fresh;
    });
    bar.querySelector(".go").addEventListener("click", addPicked);
    bar.querySelector(".clear").addEventListener("click", () => { PICKED.clear(); restorePicks(); renderPickBar(); });
  }
  const sel = bar.querySelector(".target"), keep = sel.value;
  sel.innerHTML = EXPERIMENTS.map(x => `<option value="${x.slug}">${x.title} (${x.slug})</option>`).join("")
    + `<option value="__new__">new experiment…</option>`;
  if (keep) sel.value = keep;
  if (!EXPERIMENTS.length) sel.value = "__new__";
  sel.dispatchEvent(new Event("change"));
  bar.querySelector(".count").textContent = `${PICKED.size} run${PICKED.size === 1 ? "" : "s"} ticked`;
  bar.querySelector(".label").hidden = PICKED.size !== 1;
}
document.addEventListener("change", e => {
  if (!e.target.matches("#table input.pick")) return;
  e.target.checked ? PICKED.add(e.target.dataset.run) : PICKED.delete(e.target.dataset.run);
  renderPickBar();
});
async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
  let data = {}; try { data = await r.json(); } catch {}
  if (!r.ok) throw new Error(data.error || `${r.status}`);
  return data;
}
async function addPicked() {
  const bar = document.getElementById("pickbar"), msg = bar.querySelector(".msg");
  let slug = bar.querySelector(".target").value;
  try {
    if (slug === "__new__") {
      slug = bar.querySelector(".new-slug").value.trim();
      const title = bar.querySelector(".new-title").value.trim() || slug;
      await post("/api/experiments/new", {slug, title});
      EXPERIMENTS.unshift({slug, title});
    }
    const label = PICKED.size === 1 ? bar.querySelector(".label").value.trim() : "";
    await post(`/api/experiment/${encodeURIComponent(slug)}/add`, {runs: [...PICKED], label});
    msg.innerHTML = `added to <a href="/experiment/${encodeURIComponent(slug)}">${slug}</a>`;
    PICKED.clear(); restorePicks(); renderPickBar(); bar.hidden = false; pollIndex();
  } catch (err) { msg.textContent = `failed: ${err.message}`; }
}

// ---- an experiment's page: edit its text and labels, take runs out, the runs overlaid
let EXPERIMENT = null, XRUNS = [];
const RUN_COLORS = ["#3b5bdb", "#e8590c", "#2b8a3e", "#ae3ec9", "#0c8599", "#c2255c", "#5c940d", "#862e9c", "#d9480f", "#1864ab"];
function runColor(i) { return RUN_COLORS[i % RUN_COLORS.length]; }
async function saveExperiment() {
  const fields = {};
  document.querySelectorAll("[data-field]").forEach(el => { fields[el.dataset.field] = el.tagName === "TEXTAREA" ? el.value : el.textContent.trim(); });
  const out = document.getElementById("saved");
  try { await post(`/api/experiment/${encodeURIComponent(EXPERIMENT)}/update`, fields); out.textContent = "saved"; }
  catch (err) { out.textContent = `failed: ${err.message}`; }
  setTimeout(() => { out.textContent = ""; }, 2500);
}
async function deleteExperiment() {
  if (!confirm(`Delete experiment ${EXPERIMENT}? Its runs stay.`)) return;
  await post(`/api/experiment/${encodeURIComponent(EXPERIMENT)}/delete`);
  location.href = "/experiments";
}
async function removeRun(id) {
  await post(`/api/experiment/${encodeURIComponent(EXPERIMENT)}/remove`, {runs: [id]});
  location.reload();
}
document.addEventListener("change", async e => {
  if (!e.target.matches("input.label-edit")) return;
  try { await post(`/api/experiment/${encodeURIComponent(EXPERIMENT)}/label`, {run: e.target.dataset.run, label: e.target.value.trim()}); pollExperiment(); }
  catch (err) { alert(`label not saved: ${err.message}`); }
});
async function newExperiment() {
  const slug = document.getElementById("new-slug").value.trim(), title = document.getElementById("new-title").value.trim() || slug;
  const question = document.getElementById("new-question").value.trim(), msg = document.getElementById("new-msg");
  try { await post("/api/experiments/new", {slug, title, question}); location.href = `/experiment/${encodeURIComponent(slug)}`; }
  catch (err) { msg.textContent = `failed: ${err.message}`; }
}

function drawExperiment() {
  document.querySelectorAll(".swatch").forEach(el => { el.style.background = runColor(Number(el.style.getPropertyValue("--i"))); });
  const cfg = {responsive: true, displaylogo: false, displayModeBar: "hover"};
  const tAxis = (title) => ({...layout(true, title).yaxis, type: "log", autorange: "reversed", title: {text: "t (cooling →)", font: {size: 11, color: css("--muted")}}});
  const lay = (ytitle, ylog) => { const L = layout(ylog, ytitle); L.xaxis = tAxis(); L.showlegend = true; L.legend = {orientation: "h", y: 1.12}; L.margin.t = 28; return L; };
  if (!XRUNS.length) return;
  Plotly.react("x_eval", XRUNS.map((r, i) => ({x: r.eval.map(p => p[0]), y: r.eval.map(p => p[1]), mode: "lines+markers", type: "scatter",
    name: r.label, line: {width: 1.8, color: runColor(i)}, marker: {size: 4, color: runColor(i)},
    hovertemplate: `${r.label}<br>t %{x:.3g}<br>held-out %{y:.4f}<extra></extra>`})), lay("−ℓ / (N·d)", false), cfg);
  Plotly.react("x_train", XRUNS.map((r, i) => ({x: r.t, y: r.nll, mode: "lines", type: "scatter", name: r.label,
    line: {width: 1.4, color: runColor(i)}, hovertemplate: `${r.label}<br>t %{x:.3g}<br>−ℓ/(N·d) %{y:.4f}<extra></extra>`})), lay("−ℓ / (N·d)", false), cfg);
  const floor = XRUNS.find(r => r.floor)?.floor;
  const tl = layout(true, "t", "row kept"); tl.showlegend = true; tl.legend = {orientation: "h", y: 1.12}; tl.margin.t = 28;
  if (floor) tl.shapes = [{type: "line", xref: "paper", x0: 0, x1: 1, y0: floor, y1: floor, line: {color: css("--muted"), width: 1, dash: "dash"}}];
  Plotly.react("x_t", XRUNS.map((r, i) => ({x: r.t.map((_, k) => k), y: r.t, mode: "lines", type: "scatter", name: r.label,
    line: {width: 1.6, color: runColor(i)}, hovertemplate: `${r.label}<br>row %{x}<br>t %{y:.3g}<extra></extra>`})), tl, cfg);
  // alive atoms: one small panel per level, every run in its colour
  const levels = Math.max(...XRUNS.map(r => r.alive.length ? r.alive[0].length : 0));
  const cols = Math.min(5, levels), rows = Math.ceil(levels / cols), traces = [];
  const base = layout(false, ""), al = {...base, grid: {rows, columns: cols, pattern: "independent", xgap: 0.06, ygap: 0.18},
    showlegend: false, margin: {l: 36, r: 8, t: 22, b: 30}, annotations: []};
  for (let l = 0; l < levels; l++) {
    const ax = l === 0 ? "" : String(l + 1);
    XRUNS.forEach((r, i) => traces.push({x: r.t, y: r.alive.map(a => a[l]), xaxis: `x${ax}`, yaxis: `y${ax}`, mode: "lines", type: "scatter",
      name: r.label, line: {shape: "hv", width: 1.6, color: runColor(i)}, hovertemplate: `${r.label}<br>level ${l}: %{y} alive at t %{x:.3g}<extra></extra>`}));
    al[`xaxis${ax}`] = {...base.xaxis, type: "log", autorange: "reversed", title: undefined, showticklabels: l >= levels - cols};
    al[`yaxis${ax}`] = {...base.yaxis, title: undefined, rangemode: "tozero"};
    al.annotations.push({text: `level ${l}`, xref: `x${ax} domain`, yref: `y${ax} domain`, x: 0, y: 1.02, xanchor: "left", yanchor: "bottom",
      showarrow: false, font: {size: 11, color: css("--muted")}});
  }
  document.getElementById("x_alive").style.height = `${Math.max(1, rows) * 150 + 40}px`;
  Plotly.react("x_alive", traces, al, cfg);
}
async function pollExperiment() {
  if (!EXPERIMENT) return;
  const [data, table] = await Promise.all([
    (await fetch(`/api/experiment/${encodeURIComponent(EXPERIMENT)}/data`)).json(),
    (await fetch(`/api/experiment/${encodeURIComponent(EXPERIMENT)}/members`)).text()]);
  XRUNS = data;
  const box = document.getElementById("members"), focused = document.activeElement?.classList.contains("label-edit");
  if (!focused) box.innerHTML = table;   // never under the cursor of a label being typed
  drawExperiment();
}
"""


HIDDEN = {"defaults", "L", "scales"}
"""What a run records that is not shown among its settings."""
PAGE_SIZE = 25  # runs per index page by default (the page's PAGE_SIZES offers the rest)
LAYOUT_KEY = "index.columns"  # what the store keeps the index's {order, widths} under
STRIDES = (1, 2, 5, 10, 20, 50, 100)  # the animation's stride choices (in step with the JS)
MAX_FRAMES = 400  # the animation starts at the stride that loads at most about this many
MAX_NODES = 3_000_000  # … and at most about this many nodes of their trees, all frames together


def tree_nodes(params: dict[str, Any]) -> int:
    """The nodes of the tree of one frame of a fit of ``params`` (``frames.Tree``): at every
    level its prefixes, no more than the tree keeps.  Nothing where the fit does not say how
    many atoms a level has."""
    atoms, levels = params.get("atoms"), params.get("levels")
    if not (isinstance(atoms, int) and isinstance(levels, int)):
        return 0
    return sum(min(TREE_NODES, atoms**depth) for depth in range(1, levels + 1))


def first_stride(kept: int, params: dict[str, Any]) -> int:
    """The stride the animation of ``kept`` frames starts at: the least that loads no more
    than ``MAX_FRAMES`` frames and ``MAX_NODES`` nodes of their trees."""
    nodes = tree_nodes(params)
    fits = (s for s in STRIDES if s * MAX_FRAMES >= kept and s * MAX_NODES >= kept * nodes)
    return next(fits, STRIDES[-1])


PER_DIM = ("train", "eval", "target", "last_train", "last_eval")

# The flags of ``fit.py`` grouped by what each one sets, shown under the group's own names (the
# flag on hover): (group, what it is, entries of (flag, name, value → word)).  Flags not listed
# land in "other"; a flag not set, or a switch that is off, is not shown.
PARAM_GROUPS: tuple[tuple[str, str, tuple[tuple[str, str, dict[Any, str]], ...]], ...] = (
    (
        "truth",
        "the cascade the data are drawn from, itself drawn from the prior",
        (
            ("ks", "K", {}),
            ("d", "d", {}),
            ("affine", "rule", {True: "affine"}),
            ("equal_weights", "weights", {True: "equal"}),
            ("seed", "seed", {}),
        ),
    ),
    (
        "data",
        "the data, the held-out data, and how an endpoint is seen",
        (
            ("n", "N", {}),
            ("eval_n", "held-out N", {}),
            ("observation", "law", {}),
            ("sigma", "σ", {}),
            ("amount", "a", {}),
            ("temperature", "t of the data", {}),
        ),
    ),
    (
        "fit",
        "the cascade fitted (cascade.density.model)",
        (
            ("atoms", "Q", {}),
            ("levels", "levels", {0: "the truth's"}),
            ("no_scales", "scales", {True: "none"}),
        ),
    ),
    (
        "paths",
        "the paths a datum has (cascade.density.search)",
        (
            ("paths", "S", {}),
            ("width", "W", {0: "2 S"}),
            ("all_paths", "all", {True: "every path"}),
        ),
    ),
    (
        "potential",
        "the weights of the priors in the potential (cascade.density.objective)",
        (("prior", "γ", {}), ("dirichlet", "α", {})),
    ),
    (
        "step",
        "one step of the walk (cascade.dynamics.em_step)",
        (
            ("caution", "c", {}),
            ("noise", "ε", {}),
            ("blocks", "metric", {True: "blocks"}),
            ("stiff", "κ", {}),
            ("time", "τ", {}),
        ),
    ),
    (
        "settling",
        "when the walk at one temperature is taken to be at rest (cascade.dynamics.annealing)",
        (
            ("steps", "steps", {}),
            ("settle", "settle", {}),
            ("rest", "rest", {}),
            ("least", "least", {}),
            ("most", "most", {}),
        ),
    ),
    (
        "cooling",
        "the temperatures, and the data the walk sees at each",
        (
            ("hot", "hot", {}),
            ("step", "step", {}),
            ("stop", "stop", {0: "at the data's t"}),
            ("patience", "patience", {0: "none"}),
            ("noised", "data", {True: "noised"}),
            ("sigma_unknown", "σ", {True: "unknown"}),
        ),
    ),
    (
        "run",
        "how it was run, and how often a row of it is kept",
        (("walk_seed", "walk seed", {}), ("every", "a row every", {})),
    ),
)

# The index table's columns in their order: (id, label, sort key or "", numeric, tip).  The id
# is what a kept layout refers to, so it stays when a label changes.
INDEX_COLUMNS: tuple[tuple[str, str, str, bool, str], ...] = (
    ("select", "", "", False, "tick runs to put them in an experiment"),
    ("id", "id", "id", False, "click a header to sort, drag it to move, drag its edge to resize"),
    ("name", "name", "name", False, "why the run exists"),
    ("scene", "scene", "scene", False, "the truth and the data, from the params"),
    ("method", "method", "method", False, "the fit's settings that differ from the defaults"),
    ("experiments", "experiments", "", False, "the experiments the run is in"),
    ("added", "added", "added", False, ""),
    ("status", "status", "status", False, ""),
    ("seed", "seed", "seed", True, ""),
    ("elapsed", "elapsed", "elapsed", True, ""),
    (
        "endpoint",
        "KL/(N·d)",
        "endpoint",
        True,
        "KL(truth ‖ fit) at the data's temperature on the held-out data, per sample per "
        "dimension (per sample on hover)",
    ),
    (
        "transport",
        "W₂/floor",
        "transport",
        True,
        "Wasserstein-2 distance between the fitted and the true endpoint laws, over its floor: the "
        "same distance for the true endpoints with weights counted from the training data. 1 is "
        "as good as knowing the endpoints (data units on hover)",
    ),
    (
        "train",
        "train −ℓ/(N·d)",
        "train",
        True,
        "−ℓ per datum per dimension on the training data, at the step of the best held-out score",
    ),
    (
        "eval",
        "eval −ℓ/(N·d)",
        "eval",
        True,
        "−ℓ per datum per dimension on the held-out data, same step and t",
    ),
    (
        "target",
        "target −ℓ/(N·d)",
        "target",
        True,
        "the truth's −ℓ per datum per dimension on the held-out data, same t: the reference"
        " near the data's temperature (at hot t a coarser fit can score better)",
    ),
    ("setup", "params", "", False, "noise, atoms and paths; all params on a click"),
    ("actions", "", "", False, ""),
)


def _show(v: Any) -> str:
    """A param value for a pill: lists as ``3×2``, floats trimmed."""
    if isinstance(v, list):
        held: list[Any] = v  # pyright: ignore[reportUnknownVariableType]
        return "×".join(_show(x) for x in held)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _number(v: Any) -> float | None:
    """A param as a float, ``None`` if unset or not a positive number."""
    try:
        f = float(v)
    except TypeError, ValueError:
        return None
    return f if f > 0.0 else None


def _fmt_param(v: Any) -> str:
    if isinstance(v, float):
        return "∞" if math.isinf(v) else f"{v:g}"
    if v is None:
        return "—"
    return _show(v)


def _finite_or_none(v: float | None) -> float | None:
    return v if v is not None and math.isfinite(v) else None


def data_dim(params: dict[str, Any]) -> int:
    """The data's dimension ``d`` from a run's params (the nll is shown per dimension)."""
    return max(1, int(params.get("d") or 1))


def noise_of(params: dict[str, Any]) -> float | None:
    """``σ`` as the page reads it: the root of the temperature of the data, which the cooling
    ends at (for a law that is no Gaussian, ``1 / a``)."""
    floor = _number(params.get("temperature"))
    return None if floor is None else math.sqrt(floor)


def when(ts: float | None) -> str:
    """A stored ``time.time()`` as local ``YYYY-MM-DD HH:MM`` (empty when unset)."""
    return "" if ts is None else time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def status_pill(status: str) -> str:
    return f"<span class='status status-{html.escape(status)}'>{html.escape(status)}</span>"


def grouped_params_html(params: dict[str, Any]) -> str:
    """The params grouped by what each flag sets (``PARAM_GROUPS``), one row per group: the
    group, then its fields as pills (the flag and its value on hover)."""
    used: set[str] = set(HIDDEN)
    rows: list[tuple[str, str, str]] = []

    def pill(flag: str, field: str, value: Any, names: dict[Any, str]) -> str:
        shown = _show(value) if isinstance(value, list) else names.get(value, _show(value))
        tip = html.escape(f"--{flag.replace('_', '-')} {_show(value)}", quote=True)
        return (
            f"<span class='kv' title='{tip}'><b>{html.escape(field)}</b>{html.escape(shown)}</span>"
        )

    def set_(value: Any) -> bool:
        return value is not None and value is not False

    for group, about, entries in PARAM_GROUPS:
        used.update(flag for flag, _, _ in entries)
        pills = "".join(
            pill(flag, field, params[flag], names)
            for flag, field, names in entries
            if set_(params.get(flag))
        )
        if pills:
            rows.append((group, about, f"<span class='params'>{pills}</span>"))
    rest = "".join(pill(k, k, v, {}) for k, v in params.items() if k not in used and set_(v))
    if rest:
        rows.append(("other", "flags not in a group", f"<span class='params'>{rest}</span>"))
    body = "".join(
        f"<span class='pg-name' title='{html.escape(about, quote=True)}'>{html.escape(group)}</span>{pills}"
        for group, about, pills in rows
    )
    title = html.escape(json.dumps(params), quote=True)
    return f"<div class='pgroups' title='{title}'>{body}</div>"


def setup_cell(run: dict[str, Any]) -> str:
    """The index's params cell: the noise, the atoms and the paths on one line (the scene
    and the method have their own columns), the whole grouped view one click away."""
    params = run["params"]
    seen = (
        f"σ {_show(params.get('sigma'))}"
        if params.get("observation", "gaussian") == "gaussian"
        else f"a {_show(params.get('amount'))}"
    )
    line = " · ".join([seen, f"Q {_show(params.get('atoms'))}", f"S {_show(params.get('paths'))}"])
    eid = html.escape(str(run["id"]), quote=True)
    return (
        f"<div class='setup'><details data-id='{eid}'><summary><span class='fit'>{html.escape(line)}</span>"
        f"<span class='more'>all params</span></summary>{grouped_params_html(params)}</details></div>"
    )


def chips(memberships: list[dict[str, Any]]) -> str:
    """A run's experiments as small links (the label it has there on hover)."""
    out: list[str] = []
    for m in memberships:
        tip = html.escape(
            f"{m['title']}" + (f" — as “{m['label']}”" if m.get("label") else ""), quote=True
        )
        href = html.escape(f"/experiment/{m['slug']}", quote=True)
        out.append(f"<a class='chip' href='{href}' title='{tip}'>{html.escape(m['slug'])}</a>")
    return "<span class='chips'>" + "".join(out) + "</span>"


def name_html(r: dict[str, Any]) -> str:
    """The run's name (``unnamed`` when empty)."""
    return html.escape(r["name"]) if r["name"] else "<span class='unnamed'>unnamed</span>"


def kl_text(v: float | None, se: float | None) -> str:
    """``KL ± se`` in nats per datum, three significant digits."""
    if v is None:
        return "—"
    return f"{v:.3g}" + ("" if se is None else f" <small>± {se:.2g}</small>")


def kl_dim_cell(end: dict[str, Any] | None, dim: int) -> str:
    """The held-out ``KL(truth ‖ fit)`` per sample per dimension (the unit of the −ℓ/(N·d)
    columns beside it), per sample on hover; empty when not scored."""
    kl = None if end is None else end.get("kl")
    if kl is None or end is None:
        return "<td class='num'></td>"
    se = end.get("kl_se")
    tip = html.escape(
        f"{kl:.4g}" + ("" if se is None else f" ± {se:.2g}") + " nats per sample", quote=True
    )
    shown = kl_text(kl / dim, None if se is None else se / dim)
    return f"<td class='num' data-v='{kl / dim}' title='{tip}'>{shown}</td>"


def transport_ratio(end: dict[str, Any] | None) -> float | None:
    """``W₂ / floor`` of the endpoint row, ``None`` when not scored."""
    if end is None or end.get("w2") is None or not end.get("w2_floor"):
        return None
    return float(end["w2"]) / float(end["w2_floor"])


def transport_cell(end: dict[str, Any] | None) -> str:
    """The Wasserstein-2 distance between the fitted and the true endpoint laws over its floor
    (the true endpoints with weights counted from the training data: 1 is as good as knowing
    the endpoints); both in data units on hover; empty when not scored."""
    ratio = transport_ratio(end)
    if ratio is None or end is None:
        return "<td class='num'></td>"
    tip = html.escape(f"W2 {end['w2']:.4g}, floor {end['w2_floor']:.4g}, data units", quote=True)
    return f"<td class='num' data-v='{ratio}' title='{tip}'>{ratio:.3f}</td>"


def endpoint_row(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The endpoint law's row of a run's results."""
    return next((r for r in results if r["level"] == -1), None)


def delete_button(run: dict[str, Any], back: str) -> str:
    """A button that deletes the run through the server (``back``: where to go afterwards;
    empty refreshes the index table in place)."""
    name = html.escape(json.dumps(run["name"]), quote=True)
    eid = html.escape(json.dumps(run["id"]), quote=True)
    return f"<button class='del' onclick='del({eid}, {name}, \"{back}\")'>Delete</button>"


def results_table(results: list[dict[str, Any]], dim: int) -> str:
    """The evaluation of a run for its page: the divergence from the truth (the score), the
    transport distance, then per level the atoms of the fit and of the truth."""
    head = "<header><h2>Recovery <small>against the truth the data was drawn from</small></h2></header>"
    if not results:
        return f"<section class='card'>{head}<p class='empty'>Not evaluated.</p></section>"
    end = endpoint_row(results)
    out = [f"<section class='card flush'>{head}"]
    if end is not None and end.get("kl") is not None:
        out.append(
            "<p class='note'>KL(truth ‖ fit) on the held-out data <b>"
            f"{kl_text(end['kl'], end.get('kl_se'))}</b> nats per datum "
            f"<small>({end['kl'] / dim:.3g} per datum·dim)</small> — at the data's temperature, "
            "0 when the laws agree.</p>"
        )
    else:
        out.append("<p class='note'>No divergence scored.</p>")
    if end is not None and end.get("w2") is not None:
        ratio = transport_ratio(end)
        out.append(
            f"<p class='note'>Transport distance between the fitted and the true endpoint laws: W₂ <b>{end['w2']:.4g}</b> "
            "in data units (the root of the mass-weighted mean squared distance the fitted endpoints must move to "
            "become the true ones)"
            + (
                ""
                if ratio is None
                else f" · floor <b>{end['w2_floor']:.4g}</b>, the same distance for the true endpoints with weights "
                f"counted from the training data · ratio <b>{ratio:.3f}</b>, 1 when only that sampling error is left"
            )
            + ".</p>"
        )
    out.append(
        "<div class='table-wrap'><table class='grid'><thead><tr><th>level</th>"
        "<th class='num'>alive / truth</th></tr></thead><tbody>"
    )
    for r in results:
        name = (
            "<b>endpoint law</b> <small>(paths)</small>"
            if r["level"] == -1
            else f"level {r['level']}"
        )
        out.append(
            f"<tr><td>{name}</td><td class='num'>{r['alive']} / {r['truth_atoms']}</td></tr>"
        )
    out.append("</tbody></table></div></section>")
    return "\n".join(out)


def nll_cells(s: dict[str, Any] | None, dim: int = 1) -> str:
    """Three cells, train, held-out and the truth's held-out ``−ℓ`` per datum per dimension
    (``Store.nll_summary`` divided by ``dim``) from one step row; the hover gives that row's
    ``t``, the gaps and the last scores, in the same units."""
    if s is None:
        return "<td class='num'></td>" * 3
    s = {k: v / dim if k in PER_DIM and v is not None else v for k, v in s.items()}

    def cell(v: float | None, tip: str = "") -> str:
        if v is None:
            return "<td class='num' data-v=''>—</td>"
        title = f" title='{html.escape(tip, quote=True)}'" if tip else ""
        return f"<td class='num' data-v='{v}'{title}>{v:.4f}</td>"

    if s["eval"] is None:
        tip = f"last step, t = {s['t']:.3g} · no held-out data"
        return cell(s["train"], tip) + cell(None) + cell(None)
    target = s.get("target")
    vs_target = "" if target is None else f" · eval − target {s['eval'] - target:+.5f}"
    tip = (
        f"per datum per dimension (d = {dim}) · best held-out score, t = {s['t']:.3g}"
        f" · eval − train {s['eval'] - s['train']:+.5f}{vs_target}"
        f" · last: train {s['last_train']:.4f}, eval {s['last_eval']:.4f}"
        f" at t = {s['last_t']:.3g} · {s['scores']} scores"
    )
    return cell(s["train"], tip) + cell(s["eval"], tip) + cell(target, tip)


def plot_card(div_id: str, title: str, sub: str) -> str:
    return f"<section class='card'><header><h2>{title}</h2><span class='sub'>{sub}</span></header><div id='{div_id}' class='plot'></div></section>"


def page(title: str, body: str, script: str = "") -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><script src='{PLOTLY}'></script>"
        f"<style>{CSS}</style></head><body><script>{JS}</script><main>{body}</main>{script}</body></html>"
    )


def nav(current: str) -> str:
    """The two indexes, the current one marked."""
    links = (("runs", "Runs", "/"), ("experiments", "Experiments", "/experiments"))
    return (
        "<nav class='tabs'>"
        + "".join(
            f"<a href='{href}'"
            + (" class='cur' aria-current='page'" if key == current else "")
            + f">{label}</a>"
            for key, label, href in links
        )
        + "</nav>"
    )


def _text_field(exp: dict[str, Any], field: str, label: str) -> str:
    return (
        f"<label class='field'><span>{label}</span><textarea data-field='{field}' rows='{3 if field != 'question' else 2}'"
        f" placeholder='{label.lower()}…'>{html.escape(exp[field] or '')}</textarea></label>"
    )


class Pages:
    """The pages of a store, each as HTML."""

    def __init__(self, store: Store) -> None:
        self.store = store

    # ------------------------------------------------------------------------ the index
    def table(
        self, sort: str = "added", descending: bool = True, page: int = 1, size: int = PAGE_SIZE
    ) -> tuple[str, int]:
        """One page of the index table, sorted and paged in the database (``size = 0``:
        every run), the page clamped to the runs there are; and the total."""
        _, total = self.store.runs_page(limit=0)
        per = size if size > 0 else max(total, 1)
        page = min(max(1, page), max(1, -(-total // per)))
        runs, total = self.store.runs_page(sort, descending, (page - 1) * per, per)
        return self._runs_table(runs, (total, page, size)), total

    def _runs_table(self, rows: list[dict[str, Any]], paging: tuple[int, int, int]) -> str:
        """The index table of ``rows``, the page ``paging = (total, page, size)`` of the
        runs: recorded on the wrapper for the pager.  It starts with a check box per run, for
        putting the ticked runs in an experiment."""
        if not rows:
            return "<p class='note'>No runs yet. Start one with <code>python -m cascade.fit --name …</code>.</p>"
        attrs = " data-total='{}' data-page='{}' data-size='{}'".format(*paging)
        head = "".join(
            f"<th data-col='{col}'"
            + (" class='num'" if num else "")
            + (f" data-key='{key}'" if key else "")
            + (f" title='{html.escape(tip, quote=True)}'" if tip else "")
            + f">{html.escape(label)}<span class='col-resize' title='drag to resize'></span></th>"
            for col, label, key, num, tip in INDEX_COLUMNS
        )
        out = [
            f"<div class='table-wrap'{attrs}><table class='grid index'><thead><tr>{head}</tr></thead><tbody>"
        ]
        for r in rows:
            elapsed = f"{r['elapsed']:.1f} s" if r["elapsed"] is not None else ""
            href = f"/run/{r['id']}"
            rid = html.escape(r["id"], quote=True)
            dim = data_dim(r["params"])
            out.append(
                "<tr>"
                f"<td><input type='checkbox' class='pick' data-run='{rid}' aria-label='select {rid}'></td>"
                f"<td><a class='id' href='{href}'>{r['id']}</a></td><td><a class='name' href='{href}'>{name_html(r)}</a></td>"
                f"<td class='mono'>{html.escape(scene_label(r['params']))}</td><td class='mono'>{html.escape(method_label(r['params']))}</td>"
                f"<td>{chips(self.store.experiments_of(r['id']))}</td>"
                f"<td class='num' data-v='{r['created']}' title='finished {when(r['finished'])}'>{when(r['created'])}</td>"
                f"<td>{status_pill(r['status'])}</td><td class='num'>{r['seed']}</td>"
                f"<td class='num' data-v='{r['elapsed'] if r['elapsed'] is not None else ''}'>{elapsed}</td>"
                f"{self._recovery_cells(r['id'], dim)}"
                f"{nll_cells(self.store.nll_summary(r['id']), dim)}"
                f"<td>{setup_cell(r)}</td>"
                f"<td>{delete_button(r, '')}</td>"
                "</tr>"
            )
            if r["error"]:
                out.append(
                    f"<tr class='error'><td></td><td colspan='{len(INDEX_COLUMNS) - 1}'>{html.escape(r['error'])}</td></tr>"
                )
        out.append("</tbody></table></div>")
        return "\n".join(out)

    def _recovery_cells(self, run_id: str, dim: int) -> str:
        """The evaluation cells of the index and of a comparison."""
        end = endpoint_row(self.store.results(run_id))
        return kl_dim_cell(end, dim) + transport_cell(end)

    def index(self) -> str:
        """The runs: the first page, the latest first; the page asks for its own size and
        order next."""
        table, total = self.table()
        count = f"{total} run{'s' if total != 1 else ''}"
        body = (
            nav("runs")
            + "<div class='head'><h1>Runs</h1><span class='status status-running'>live</span></div>"
            f"<p class='meta'>{count} · {html.escape(str(self.store.path))}</p>"
            "<div id='pickbar' class='pickbar' hidden></div>"
            "<nav class='pager top' aria-label='pages'></nav>"
            f"<section class='card flush' id='table'>{table}</section>"
            "<nav class='pager bottom' aria-label='pages'></nav>"
        )
        saved = json.dumps(self.store.ui_get(LAYOUT_KEY) or {"order": [], "widths": {}})
        groups = json.dumps(
            [{"slug": x["slug"], "title": x["title"]} for x in self.store.experiments()]
        )
        script = (
            f"<script>SERVER_PAGING = true; LAYOUT = {saved.replace('</', '<\\/')};"
            f" EXPERIMENTS = {groups.replace('</', '<\\/')}; renderPickBar();"
            " pollIndex(); setInterval(pollIndex, 3000);</script>"
        )
        return page("Runs", body, script)

    # ---------------------------------------------------------------------------- a run
    def run(self, run_id: str) -> str:
        """The page of a run: its heading, params, tiles, three plot cards with its rows as
        JSON, the animation and the evaluation.  It asks the server for more while the run is
        going."""
        run = self.store.run(run_id)
        if run is None:
            raise KeyError(f"no run {run_id}")
        steps, results = self.store.steps(run_id), self.store.results(run_id)
        memberships = self.store.experiments_of(run_id)
        params, eid = run["params"], run["id"]
        end = endpoint_row(results)
        payload = json.dumps(
            {
                "steps": steps,
                "stepwise": "every" in params,
                "levels": len(steps[0]["alive"]) if steps else 1,
                "dim": data_dim(params),
                "n": _number(params.get("n")),
                "sigma": noise_of(params),
                "snr": None,
                "status": run["status"],
                "elapsed": run["elapsed"],
                "kl": end.get("kl") if end else None,
                "kl_se": end.get("kl_se") if end else None,
                "w2": end.get("w2") if end else None,
                "w2_floor": end.get("w2_floor") if end else None,
            }
        )
        error = (
            f"<section class='card'><p class='empty' style='color: var(--bad)'>{html.escape(run['error'])}</p></section>"
            if run["error"]
            else ""
        )
        title = html.escape(run["name"]) if run["name"] else f"Run {eid}"
        scene, method = scene_label(params), method_label(params)
        kept = sum(1 for row in self.store.snapshots(run_id) if row["seq"] >= 0)
        stride = first_stride(kept, params)
        body = (
            "<a class='back' href='/'>← All runs</a>"
            f"<div class='head'><h1>{title}</h1>{status_pill(run['status'])}"
            f"<span class='grow'></span>{delete_button(run, '/')}</div>\n"
            + (
                f"<p class='labels'><span class='mono'>{html.escape(scene)}</span> · <span class='mono'>{html.escape(method)}</span></p>\n"
                if scene
                else ""
            )
            + (f"<p class='labels'>in {chips(memberships)}</p>\n" if memberships else "")
            + f"<p class='meta'>{eid} · added {when(run['created'])}</p>\n"
            f"<div>{grouped_params_html(params)}</div>\n{error}"
            f"<div id='tiles{eid}' class='tiles'></div>\n"
            + plot_card(
                f"nll{eid}",
                "Tempered negative log-likelihood",
                "per datum per dimension, with the held-out score",
            )
            + plot_card(
                f"t{eid}",
                "Read-out time t",
                "the cooling schedule, log scale; dashed: σ², where the run ends",
            )
            + plot_card(f"alive{eid}", "Live atoms per level", "")
            + f"\n<script>RUNS[{json.dumps(eid)}] = {payload}; draw({json.dumps(eid)});</script>\n"
            + self._dynamics_card(eid, stride)
            + results_table(results, data_dim(params))
        )
        poll = f"<script>setInterval(() => poll({json.dumps(run_id)}), 2000);</script>"
        return page(f"{run['name'] or 'Run'} · {run_id}", body, poll)

    @staticmethod
    def _dynamics_card(eid: str, stride: int) -> str:
        """The animation: a square figure, play/pause, the scrubber, the stride, a frame
        line.  The page fetches the scene and the frames from the server."""
        controls = (
            f"<div class='controls'><button id='play{eid}' title='play / pause'>▶</button>"
            f"<input type='range' id='scrub{eid}' min='0' max='0' value='0'>"
            f"<select id='view{eid}' title='what to draw'><option value='tree'>tree of prefixes</option>"
            "<option value='endpoints'>endpoints</option><option value='levels' selected>per level</option></select>"
            f"<select id='focus{eid}' title='which levels the per-level view shows'></select>"
            f"<select id='cut{eid}' title='the endpoints view: stop both trees after this level and show the states reached' hidden></select>"
            f"<label id='dataBox{eid}' title='show the data points' hidden>"
            f"<input type='checkbox' id='data{eid}' checked>data</label>"
            f"<select id='keep{eid}' title='hide the lightest fit atoms, states and endpoints: "
            "draw only the heaviest that together hold this part of the mass'>"
            "<option value='1' selected>every point</option><option value='0.999'>heaviest 99.9% of the mass</option>"
            "<option value='0.99'>heaviest 99%</option><option value='0.9'>heaviest 90%</option>"
            "<option value='0.5'>heaviest 50%</option></select>"
            f"<select id='stride{eid}' title='which kept points to show'></select>"
            f"<span class='info' id='info{eid}'></span></div>"
        )
        return (
            "<section class='card'><header><h2>Dynamics</h2><span class='sub'>the fit over the data "
            "and the truth — as a tree of prefixes (level 0 atoms, the atoms of the next level attached, …), as "
            "its endpoints, or level by level, each in its own plane with every fit atom joined to "
            "its nearest truth atom (distances measured in the full space); labels are weight · logit (log w).  A fit point is drawn nearly opaque at a size linear in its logit; the lightest that together hold under 1% of the mass are negligible, drawn small and half transparent; in the tree and the endpoints the truth's points are sized by the same rule as the fit's; hovering a point gives its weight and its logit against an equal share, the mass split evenly among the points that carry weight.  Affine "
            "rules: an atom is its mean displacement b + A x̄ at its input states, with a fan to "
            "its displacement at each of the truth's input states (the part of A the data see); "
            "'A' is the worst relative error of that part against the matched truth rule"
            f"</span></header><div id='dyn{eid}' class='plot dyn'></div>"
            f"{controls}<script>dynLoad({json.dumps(eid)}, {stride});</script></section>"
        )

    # ---------------------------------------------------------------------- experiments
    def payload(self, key: str) -> list[dict[str, Any]]:
        """Per run of the experiment, in order, what its overlaid plots need: the label,
        ``t`` and the train ``−ℓ/(N·d)`` per step, the held-out scores as ``(t, value)``, the
        atoms per level per step, and the temperature of the data."""
        out: list[dict[str, Any]] = []
        for r in self.store.experiment_runs(key):
            steps = self.store.steps(r["id"])
            dim = data_dim(r["params"])
            out.append(
                {
                    "id": r["id"],
                    "label": r["label"] or r["name"] or r["id"],
                    "status": r["status"],
                    "floor": _number(r["params"].get("temperature")),
                    "t": [_finite_or_none(s["t"]) for s in steps],
                    "nll": [
                        _finite_or_none(None if s["nll"] is None else s["nll"] / dim) for s in steps
                    ],
                    "eval": [
                        [s["t"], s["eval_nll"] / dim]
                        for s in steps
                        if s["eval_nll"] is not None and math.isfinite(s["eval_nll"])
                    ],
                    "alive": [s["alive"] for s in steps],
                }
            )
        return out

    def _outcome_cells(self, r: dict[str, Any]) -> str:
        """The members table's outcome columns for one run."""
        dim = data_dim(r["params"])
        levels = [x for x in self.store.results(r["id"]) if x["level"] >= 0]
        if levels:
            alive = "/".join(str(x["alive"]) for x in levels)
            same = len({x["truth_atoms"] for x in levels}) == 1
            alive_cell = alive + (f" <small>of {levels[0]['truth_atoms']}</small>" if same else "")
        else:
            steps = self.store.steps(r["id"])
            alive_cell = "/".join(map(str, steps[-1]["alive"])) if steps else ""
        summary = self.store.nll_summary(r["id"]) or {}
        best = summary.get("eval")

        def fmt(v: float | None, p: int = 4) -> str:
            return "" if v is None else f"{v:.{p}f}"

        def exp(v: float | None) -> str:
            return "" if v is None else f"{v:.2e}"

        elapsed = "" if r["elapsed"] is None else f"{r['elapsed']:.0f} s"
        return (
            f"<td class='num mono'>{alive_cell}</td>"
            f"{self._recovery_cells(r['id'], dim)}"
            f"<td class='num'>{fmt(None if best is None else best / dim)}</td>"
            f"<td class='num'>{exp(summary.get('t') if best is not None else None)}</td>"
            f"<td class='num'>{exp(self.store.coldest(r['id']))}</td>"
            f"<td class='num'>{elapsed}</td>"
        )

    def members(self, key: str) -> str:
        """An experiment's runs: label, run, status, the params that differ between them,
        then the outcomes side by side."""
        runs = self.store.experiment_runs(key)
        if not runs:
            return (
                "<p class='note'>No runs yet — tick runs on the Runs page and add them here, or "
                f"start one with <code>--experiment {html.escape(key)}</code>.</p>"
            )
        keys = varying([r["params"] for r in runs])
        head = (
            "<th>label</th><th>run</th><th>status</th>"
            + "".join(f"<th class='num param'>{html.escape(k)}</th>" for k in keys)
            + "<th class='num'>alive per level</th><th class='num' title='KL(truth ‖ fit) at the data’s temperature, held-out, per sample per dimension'>KL/(N·d)</th>"
            "<th class='num' title='Wasserstein-2 distance between the fitted and the true endpoint laws, over its floor (the true endpoints with weights counted from the training data); 1 is as good as knowing the endpoints'>W₂/floor</th>"
            "<th class='num' title='at the best held-out score'>best held-out −ℓ/(N·d)</th>"
            "<th class='num'>t there</th><th class='num'>coldest t</th><th class='num'>elapsed</th>"
            "<th></th>"
        )
        rows: list[str] = []
        for i, r in enumerate(runs):
            rid = html.escape(r["id"], quote=True)
            label = html.escape(r["label"] or "", quote=True)
            params = "".join(
                f"<td class='num mono'>{html.escape(_fmt_param(r['params'].get(k)))}</td>"
                for k in keys
            )
            rows.append(
                f"<tr><td><span class='swatch' style='--i:{i}'></span>"
                f"<input class='label-edit' data-run='{rid}' value='{label}' placeholder='{html.escape(r['name'] or r['id'], quote=True)}'></td>"
                f"<td><a class='id' href='/run/{rid}'>{r['id']}</a> "
                f"<small>{html.escape(r['name'])}</small></td><td>{status_pill(r['status'])}</td>{params}"
                f"{self._outcome_cells(r)}"
                f"<td><button class='del' onclick=\"removeRun('{rid}')\" title='take it out of this experiment (the run stays)'>Remove</button></td></tr>"
            )
        return (
            "<div class='table-wrap'><table class='grid'><thead><tr>"
            + head
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )

    def experiment(self, key: str) -> str:
        """One experiment: its question, notes and conclusion, to be edited, the members
        table and the runs overlaid: held-out and train −ℓ/(N·d) against t, t against the
        step, the atoms per level against t."""
        exp = self.store.experiment(key)
        if exp is None:
            raise KeyError(f"no experiment {key}")
        slug = exp["slug"]
        fields = "".join(
            _text_field(exp, f, label)
            for f, label in (
                ("question", "Question"),
                ("notes", "Notes"),
                ("conclusion", "Conclusion"),
            )
        )
        save = "<div class='controls'><button onclick='saveExperiment()'>Save</button><span id='saved' class='info'></span><span class='grow'></span><button class='del' onclick='deleteExperiment()'>Delete experiment</button></div>"
        title = f"<h1 contenteditable='true' spellcheck='false' data-field='title' title='click to rename'>{html.escape(exp['title'])}</h1>"
        payload = json.dumps(self.payload(key), allow_nan=False, default=str).replace("</", "<\\/")
        body = (
            "<a class='back' href='/experiments'>← All experiments</a>"
            f"<div class='head'>{title}<span class='pill refused mono'>{html.escape(slug)}</span></div>"
            f"<p class='meta'>{exp['runs']} run{'s' if exp['runs'] != 1 else ''} · created {when(exp['created'])} · id {exp['id']}</p>"
            f"<section class='card fields'>{fields}{save}</section>"
            f"<section class='card flush'><header><h2>Runs <small>the params that differ between them, then the outcomes</small></h2></header>"
            f"<div id='members'>{self.members(slug)}</div></section>"
            + plot_card(
                "x_eval",
                "Held-out −ℓ / (N·d) against t",
                "each run in its colour; cooling runs to the right",
            )
            + plot_card("x_train", "Tempered −ℓ / (N·d) against t", "on the training data")
            + plot_card("x_t", "Read-out time t against the step", "log scale; dashed: σ²")
            + "<section class='card'><header><h2>Alive atoms per level against t</h2></header><div id='x_alive' class='plot grid-plot'></div></section>"
        )
        script = (
            f"<script>EXPERIMENT = {json.dumps(slug)}; XRUNS = {payload}; drawExperiment();"
            " setInterval(pollExperiment, 10000);</script>"
        )
        return page(f"{exp['title']} · experiment", body, script)

    def experiments(self) -> str:
        """The experiments, the latest first: title, question, how many runs; a form to
        start one."""
        cards: list[str] = []
        for x in self.store.experiments():
            runs = self.store.experiment_runs(x["slug"])
            labels = ", ".join(html.escape(r["label"] or r["name"] or r["id"]) for r in runs[:6])
            more = f" and {len(runs) - 6} more" if len(runs) > 6 else ""
            concl = (
                f"<p class='conclusion'>{html.escape(x['conclusion'])}</p>"
                if x["conclusion"]
                else ""
            )
            cards.append(
                f"<a class='card xcard' href='{html.escape('/experiment/' + x['slug'], quote=True)}'>"
                f"<header><h2>{html.escape(x['title'])}</h2><span class='pill refused mono'>{html.escape(x['slug'])}</span>"
                f"<span class='grow'></span><span class='sub'>{x['runs']} run{'s' if x['runs'] != 1 else ''} · {when(x['created'])}</span></header>"
                + (f"<p class='question'>{html.escape(x['question'])}</p>" if x["question"] else "")
                + concl
                + (f"<p class='members'>{labels}{more}</p>" if runs else "")
                + "</a>"
            )
        empty = "<p class='note'>No experiments yet. Create one below, or tick runs on the Runs page.</p>"
        form = (
            "<section class='card'><header><h2>New experiment</h2></header><div class='controls'>"
            "<input id='new-slug' placeholder='slug, e.g. weight-step' pattern='[a-z0-9][a-z0-9-]*'>"
            "<input id='new-title' placeholder='title' style='flex: 1'>"
            "<button onclick='newExperiment()'>Create</button><span id='new-msg' class='info'></span></div>"
            "<div class='controls'><input id='new-question' placeholder='the question it should answer (optional)' style='flex: 1'></div></section>"
        )
        body = (
            nav("experiments")
            + "<div class='head'><h1>Experiments</h1></div>"
            + f"<p class='meta'>{len(cards)} experiment{'s' if len(cards) != 1 else ''} · named comparisons of runs · {html.escape(str(self.store.path))}</p>"
            + ("".join(cards) if cards else empty)
            + form
        )
        return page("Experiments", body)
