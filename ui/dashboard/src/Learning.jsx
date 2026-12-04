import { useEffect, useRef, useState } from "react";

const COLORS = ["#f0a35e", "#7eb6ff", "#d7c08a", "#c86bff"];

function nums(value) {
  if (!Array.isArray(value) || value.length < 2) return null;
  const out = [];
  for (const item of value) {
    const n = Number(item);
    if (!Number.isFinite(n)) return null;
    out.push(n);
  }
  return out;
}

function normalize(data) {
  if (!data || !Array.isArray(data.runs) || data.runs.length === 0) return null;
  const runs = [];
  for (const run of data.runs) {
    if (!run || typeof run.name !== "string" || run.name.length === 0) return null;
    const loss = nums(run.loss);
    const reward = nums(run.reward);
    const winRate = nums(run.win_rate);
    if (!loss || !reward || !winRate) return null;
    runs.push({ name: run.name, loss, reward, winRate });
  }
  return runs;
}

function smooth(values, weight) {
  if (weight <= 0 || values.length === 0) return values;
  const out = new Array(values.length);
  let acc = values[0];
  out[0] = acc;
  for (let i = 1; i < values.length; i += 1) {
    acc = acc * weight + values[i] * (1 - weight);
    out[i] = acc;
  }
  return out;
}

function Chart({ title, series, format }) {
  const w = 360;
  const h = 188;
  const pad = { l: 46, r: 10, t: 12, b: 22 };
  let min = Infinity;
  let max = -Infinity;
  for (const s of series) {
    for (const v of s.values) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min)) return null;
  const padY = (max - min) * 0.08 || 0.5;
  min -= padY;
  max += padY;
  const span = max - min || 1;
  const innerW = w - pad.l - pad.r;
  const innerH = h - pad.t - pad.b;
  const yOf = (v) => pad.t + (1 - (v - min) / span) * innerH;
  const xOf = (i, n) => pad.l + (n <= 1 ? 0 : (i / (n - 1)) * innerW);
  const ticks = [max, (max + min) / 2, min];

  return (
    <section className="chart">
      <h3>{title}</h3>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={title}>
        {ticks.map((tick, i) => (
          <g key={i}>
            <line x1={pad.l} x2={w - pad.r} y1={yOf(tick)} y2={yOf(tick)} />
            <text x={pad.l - 6} y={yOf(tick) + 3} textAnchor="end">
              {format(tick)}
            </text>
          </g>
        ))}
        {series.map((s, si) => (
          <path
            key={si}
            d={s.values
              .map((v, i) => `${i ? "L" : "M"}${xOf(i, s.values.length).toFixed(1)},${yOf(v).toFixed(1)}`)
              .join(" ")}
            stroke={s.color}
          />
        ))}
        <text x={w - pad.r} y={h - 4} textAnchor="end">
          step
        </text>
      </svg>
    </section>
  );
}

function Clip({ title, src }) {
  const ref = useRef(null);
  const [url, setUrl] = useState(src);
  const owned = useRef(null);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    video.muted = true;
    const pending = video.play();
    if (pending) pending.catch(() => {});
  }, [url]);

  useEffect(() => () => {
    if (owned.current) URL.revokeObjectURL(owned.current);
  }, []);

  function onFile(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    if (owned.current) URL.revokeObjectURL(owned.current);
    const next = URL.createObjectURL(file);
    owned.current = next;
    setUrl(next);
  }

  return (
    <figure>
      <figcaption>{title}</figcaption>
      <video key={url} ref={ref} src={url} controls muted playsInline preload="auto" />
      <label className="file">
        Open local clip
        <input type="file" accept="video/*" onChange={onFile} />
      </label>
    </figure>
  );
}

export function Learning() {
  const [runs, setRuns] = useState(null);
  const [isPlaceholder, setIsPlaceholder] = useState(true);
  const [error, setError] = useState("");
  const [smoothing, setSmoothing] = useState(0.6);

  useEffect(() => {
    let dead = false;
    fetch("/learning/metrics.json")
      .then((res) => {
        if (!res.ok) throw new Error("missing");
        return res.json();
      })
      .then((data) => {
        if (dead) return;
        const next = normalize(data);
        if (!next) setError("Metrics file has no runs.");
        else {
          setIsPlaceholder(data.is_real_run !== true);
          setRuns(next);
        }
      })
      .catch(() => {
        if (!dead) setError("Could not read the metrics file.");
      });
    return () => {
      dead = true;
    };
  }, []);

  function onMetricsFile(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        const next = normalize(parsed);
        if (!next) setError("That file has no loss, reward, and win_rate runs.");
        else {
          setError("");
          setIsPlaceholder(parsed.is_real_run !== true);
          setRuns(next);
        }
      } catch {
        setError("That file is not JSON.");
      }
    };
    reader.readAsText(file);
  }

  const series = (key) =>
    (runs || []).map((run, i) => ({
      color: COLORS[i % COLORS.length],
      values: smooth(run[key], smoothing),
    }));

  return (
    <div className="learn">
      <div className="learn-bar">
        <label>
          Smoothing
          <input
            type="range"
            min="0"
            max="0.95"
            step="0.05"
            value={smoothing}
            onChange={(e) => setSmoothing(Number(e.target.value))}
          />
          <span>{Math.round(smoothing * 100)}</span>
        </label>
        <label className="file">
          Open local metrics
          <input type="file" accept="application/json,.json" onChange={onMetricsFile} />
        </label>
        {runs ? (
          <ul className="legend">
            {runs.map((run, i) => (
              <li key={`${run.name}-${i}`}>
                <i style={{ background: COLORS[i % COLORS.length] }} />
                {run.name}
              </li>
            ))}
          </ul>
        ) : null}
      </div>
      {isPlaceholder && runs ? (
        <p
          className="note"
          style={{
            background: "rgba(217, 119, 6, 0.16)",
            border: "1px solid #d97706",
            color: "#fde68a",
            padding: "8px 12px",
            borderRadius: "6px",
            fontWeight: 600,
          }}
        >
          DEMO PLACEHOLDER DATA: replace public/learning/metrics.json with real W&amp;B export (set "is_real_run": true) before judging.
        </p>
      ) : null}
      {error ? <p className="note">{error}</p> : null}
      {runs ? (
        <div className="charts">
          <Chart title="Loss" series={series("loss")} format={(v) => v.toFixed(2)} />
          <Chart title="Reward" series={series("reward")} format={(v) => v.toFixed(2)} />
          <Chart title="Win rate" series={series("winRate")} format={(v) => `${Math.round(v * 100)}%`} />
        </div>
      ) : (
        <p className="sub">{error ? "" : "Reading metrics…"}</p>
      )}
      <div className="clips">
        <Clip title="Epoch 1" src="/learning/epoch1.mp4" />
        <Clip title="Final" src="/learning/final.mp4" />
      </div>
    </div>
  );
}
