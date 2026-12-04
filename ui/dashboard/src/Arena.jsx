import { useEffect, useRef } from "react";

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

function drawRank(ctx, x, y, cw, ch, label) {
  if (x < 0 || y < 0 || x >= COLS || y >= ROWS) return;
  const px = (x + 0.5) * cw;
  const py = (y + 0.5) * ch;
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

function drawChosen(ctx, x, y, cw, ch) {
  if (x < 0 || y < 0 || x >= COLS || y >= ROWS) return;
  const px = (x + 0.5) * cw;
  const py = (y + 0.5) * ch;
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
    ctx.fillText("Waiting for the policy stream", w / 2, h / 2);
    return;
  }

  let max = 1;
  for (const row of frame.heatmap) {
    for (const v of row) if (v > max) max = v;
  }
  for (let r = 0; r < ROWS; r += 1) {
    for (let c = 0; c < COLS; c += 1) {
      const t = Math.max(0, Math.min(1, frame.heatmap[r][c] / max));
      if (t < 0.03) continue;
      ctx.fillStyle = heatColor(t);
      const pad = Math.min(cw, ch) * 0.08;
      ctx.fillRect(c * cw + pad, r * ch + pad, cw - pad * 2, ch - pad * 2);
    }
  }

  // zone is canonical [row 0..7, col 0..11]; drawRank/drawChosen take (col -> x, row -> y).
  frame.plays.forEach((play, i) => {
    drawRank(ctx, play.zone[1], play.zone[0], cw, ch, String(i + 1));
  });
  drawChosen(ctx, frame.zone[1], frame.zone[0], cw, ch);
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

  const phone = source === "phone";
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
        <span>
          {frame
            ? `Chosen ${slotName(frame.slot)} · r${Math.round(frame.zone[0])}, c${Math.round(frame.zone[1])}`
            : "No frame yet"}
        </span>
      </div>
    </section>
  );
}
