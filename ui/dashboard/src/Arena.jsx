import { useEffect, useRef } from "react";
import { zoneCenter, zoneText } from "./feed.js";

const COLS = 12;
const ROWS = 8;

function heatColor(t) {
  const r = Math.round(50 + 205 * t);
  const g = Math.round(70 + 80 * (1 - Math.abs(t - 0.55)));
  const b = Math.round(190 * (1 - t));
  const a = 0.16 + 0.5 * t;
  return `rgba(${r},${g},${b},${a})`;
}

function drawTower(ctx, x, y, king, ally) {
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = ally ? "#f3e6c4" : "#9eb0c4";
  ctx.strokeStyle = "rgba(0,0,0,0.45)";
  ctx.lineWidth = 2;
  if (king) {
    ctx.beginPath();
    ctx.arc(0, 0, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = ally ? "#c4523a" : "#3d6ea8";
    ctx.fillRect(-4, -8, 8, 11);
  } else {
    ctx.fillRect(-9, -9, 18, 18);
    ctx.strokeRect(-9, -9, 18, 18);
  }
  ctx.restore();
}

function drawRank(ctx, zone, cw, ch, label) {
  const { x: px, y: py } = zoneCenter(zone, cw, ch);
  const rad = Math.min(cw, ch) * 0.22;
  ctx.beginPath();
  ctx.arc(px, py, rad, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(8,12,16,0.82)";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#f4f7fb";
  ctx.stroke();
  ctx.fillStyle = "#f4f7fb";
  ctx.font = "700 12px Inter, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, px, py + 0.5);
}

function drawChosen(ctx, zone, cw, ch) {
  const { x: px, y: py } = zoneCenter(zone, cw, ch);
  ctx.beginPath();
  ctx.arc(px, py, Math.min(cw, ch) * 0.4, 0, Math.PI * 2);
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#f7f4ea";
  ctx.stroke();
}

function paint(ctx, w, h, frame) {
  const cw = w / COLS;
  const ch = h / ROWS;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#143024";
  ctx.fillRect(0, 0, w, h);

  for (let r = 0; r < ROWS; r += 1) {
    for (let c = 0; c < COLS; c += 1) {
      ctx.fillStyle = (r + c) % 2 === 0 ? "#18402e" : "#143628";
      ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
    }
  }

  const riverY = 4 * ch - ch * 0.22;
  ctx.fillStyle = "#1a5278";
  ctx.fillRect(0, riverY, w, ch * 0.44);
  ctx.fillStyle = "#6a5434";
  for (const c of [2, 9]) {
    ctx.fillRect(c * cw + cw * 0.18, riverY - ch * 0.1, cw * 0.64, ch * 0.64);
  }

  drawTower(ctx, w / 2, 0.72 * ch, true, false);
  drawTower(ctx, 1.5 * cw, 1.55 * ch, false, false);
  drawTower(ctx, 10.5 * cw, 1.55 * ch, false, false);
  drawTower(ctx, 1.5 * cw, 6.45 * ch, false, true);
  drawTower(ctx, 10.5 * cw, 6.45 * ch, false, true);
  drawTower(ctx, w / 2, 7.28 * ch, true, true);

  ctx.font = "600 11px Inter, system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillStyle = "rgba(232,238,246,0.72)";
  ctx.textBaseline = "top";
  ctx.fillText("ENEMY", w - 8, 6);
  ctx.textBaseline = "bottom";
  ctx.fillText("ALLY", w - 8, h - 6);

  if (!frame) {
    ctx.fillStyle = "rgba(8, 12, 16, 0.4)";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#e8eef6";
    ctx.font = "600 16px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Waiting for a frame", w / 2, h / 2);
    return;
  }

  if (frame.spatial) drawUnits(ctx, cw, ch, frame.spatial);

  if (frame.heatmap) {
    // Tile probabilities share one total over 96 tiles, so scale to the hottest tile.
    let max = 0;
    for (const row of frame.heatmap) {
      for (const v of row) if (v > max) max = v;
    }
    for (let r = 0; r < ROWS; r += 1) {
      for (let c = 0; c < COLS; c += 1) {
        const t = max > 0 ? Math.max(0, frame.heatmap[r][c] / max) : 0;
        if (t < 0.03) continue;
        ctx.fillStyle = heatColor(t);
        const pad = Math.min(cw, ch) * 0.08;
        ctx.fillRect(c * cw + pad, r * ch + pad, cw - pad * 2, ch - pad * 2);
      }
    }
  }

  if (frame.plays) {
    for (let i = frame.plays.length - 1; i >= 0; i -= 1) {
      drawRank(ctx, frame.plays[i].zone, cw, ch, String(i + 1)); // best play last, on top of any sharing its tile
    }
  }
  if (frame.zone && frame.slot > 0) drawChosen(ctx, frame.zone, cw, ch);
}

const SPATIAL_ROWS = 16;
const SPATIAL_COLS = 12;

function peak(grid, ch0, ch1, row, col) {
  let m = 0;
  const baseRow = row * 2;
  for (let ch = ch0; ch < ch1; ch += 1) {
    const chBase = ch * SPATIAL_ROWS * SPATIAL_COLS;
    for (let sr = baseRow; sr < baseRow + 2; sr += 1) {
      const v = grid[chBase + sr * SPATIAL_COLS + col];
      if (v > m) m = v;
    }
  }
  return m;
}

function drawUnits(ctx, cw, ch, grid) {
  if (!grid || grid.length !== 14 * SPATIAL_ROWS * SPATIAL_COLS) return;
  for (let r = 0; r < ROWS; r += 1) {
    for (let c = 0; c < COLS; c += 1) {
      const ally = peak(grid, 0, 6, r, c);
      const enemy = peak(grid, 6, 12, r, c);
      if (ally < 0.02 && enemy < 0.02) continue;
      const enemyMark = enemy >= ally;
      const t = Math.max(0, Math.min(1, enemyMark ? enemy : ally));
      ctx.beginPath();
      ctx.fillStyle = enemyMark ? "rgba(158, 186, 214, 0.95)" : "rgba(243, 230, 196, 0.95)";
      ctx.arc((c + 0.5) * cw, (r + 0.5) * ch, Math.min(cw, ch) * (0.1 + 0.18 * t), 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function drawCanvas(canvas, frame) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width < 2 || height < 2) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.round(width * dpr);
  const bh = Math.round(height * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  paint(ctx, width, height, frame);
}

const SLOTS = ["wait", "hand slot 1", "hand slot 2", "hand slot 3", "hand slot 4"];

function slotName(slot) {
  return SLOTS[slot] || `slot ${slot}`;
}

function footerText(frame) {
  const parts = [];
  if (frame.zone && Number.isFinite(frame.slot)) {
    parts.push(`Chosen ${slotName(frame.slot)}${frame.slot > 0 ? ` · ${zoneText(frame.zone)}` : ""}`);
  }
  if (typeof frame.elixir === "number" && Number.isFinite(frame.elixir)) {
    parts.push(`Elixir ${(Math.max(0, Math.min(1, frame.elixir)) * 10).toFixed(1)}`);
  }
  if (frame.source === "usb_phone") parts.push("USB phone stream");
  else if (frame.source === "local_sim") parts.push("Local sim stream");
  return parts.join(" · ");
}

export function Arena({ frame, source }) {
  const ref = useRef(null);
  const frameRef = useRef(frame);
  frameRef.current = frame;

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return undefined;
    const draw = () => drawCanvas(canvas, frameRef.current);
    draw();
    const obs = new ResizeObserver(draw);
    obs.observe(canvas);
    return () => obs.disconnect();
  }, [source]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    drawCanvas(canvas, frame);
  }, [frame, source]);

  const phone = source === "usb_phone";
  return (
    <section className={phone ? "feed phone" : "feed sim"}>
      <div className="feed-head">
        <span>{phone ? "Live USB phone" : "Local simulator"}</span>
        <span>8×12 heatmap</span>
      </div>
      <div className="bezel">
        <div className="speaker" />
        <canvas ref={ref} />
      </div>
      <div className="feed-foot">
        <div className="scale">
          <span>low</span>
          <i />
          <span>high</span>
        </div>
        <span>{frame ? footerText(frame) || "Frame" : "No frame yet"}</span>
      </div>
    </section>
  );
}
