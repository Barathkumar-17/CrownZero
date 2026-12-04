export const SOURCE_NAMES = { local_sim: "Local Simulator", usb_phone: "Live USB Phone" };

const VERSIONS = ["1.0.0", "1.1.0"];
const ROWS = 8;
const COLS = 12;

// Contract zones are [row, col]. Row 0 is the enemy end and is drawn at the top.
export function zoneCenter([row, col], cw, ch) {
  return { x: (col + 0.5) * cw, y: (row + 0.5) * ch };
}

export function zoneText([row, col]) {
  return `row ${row}, col ${col}`;
}

function parseZone(value) {
  if (!Array.isArray(value) || value.length !== 2) return null;
  const [row, col] = value;
  if (!Number.isInteger(row) || !Number.isInteger(col)) return null;
  return row >= 0 && row < ROWS && col >= 0 && col < COLS ? [row, col] : null;
}

// One socket. A slow paint keeps the newest message and drops the rest.
export class PolicyFeed {
  constructor(url, onFrame, onStatus) {
    this.url = url;
    this.onFrame = onFrame;
    this.onStatus = onStatus;
    this.attempt = 0;
    this.ws = null;
    this.timer = null;
    this.stopped = false;
    this.latest = null;
    this.armed = false;
  }

  start() {
    this.stopped = false;
    this.connect();
  }

  stop() {
    this.stopped = true;
    clearTimeout(this.timer);
    this.timer = null;
    const ws = this.ws;
    this.ws = null;
    if (!ws) return;
    ws.onopen = null;
    ws.onmessage = null;
    ws.onerror = null;
    ws.onclose = null;
    ws.close();
  }

  send(message) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(message));
    return true;
  }

  connect() {
    if (this.stopped) return;
    this.onStatus({ state: "connecting", attempt: this.attempt, delay: 0 });
    let ws;
    try {
      ws = new WebSocket(this.url);
    } catch {
      this.backoff();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      if (this.ws !== ws) return;
      this.attempt = 0;
      this.onStatus({ state: "live", attempt: 0, delay: 0 });
    };
    ws.onmessage = (ev) => {
      if (this.ws !== ws) return;
      this.latest = ev.data;
      if (this.armed) return;
      this.armed = true;
      requestAnimationFrame(() => this.flush());
    };
    ws.onerror = () => {};
    ws.onclose = () => {
      if (this.stopped || this.ws !== ws) return;
      this.ws = null;
      this.backoff();
    };
  }

  flush() {
    this.armed = false;
    const raw = this.latest;
    this.latest = null;
    if (raw != null) {
      const frame = parseMessage(raw);
      if (frame) this.onFrame(frame);
    }
    if (this.latest != null && !this.stopped) {
      this.armed = true;
      requestAnimationFrame(() => this.flush());
    }
  }

  backoff() {
    if (this.stopped) return;
    const delay = Math.min(8000, 250 * 2 ** this.attempt);
    this.attempt += 1;
    this.onStatus({ state: "reconnecting", attempt: this.attempt, delay });
    this.timer = setTimeout(() => this.connect(), delay);
  }
}

function asNumber(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function parseMessage(raw) {
  let msg;
  try {
    msg = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!msg || !VERSIONS.includes(msg.schema_version)) return null;
  if (msg.heatmap_8x12 != null) return parsePolicyMessage(msg);
  if (typeof msg.spatial_grid_b64 === "string") return parseVisionMessage(msg);
  return null;
}

const SPATIAL_COUNT = 14 * 16 * 12;

function decodeF32(b64, count) {
  if (typeof b64 !== "string") return null;
  let bin;
  try {
    bin = atob(b64);
  } catch {
    return null;
  }
  if (bin.length !== count * 4) return null;
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    const n = view.getFloat32(i * 4, true);
    if (!Number.isFinite(n)) return null;
    out[i] = n;
  }
  return out;
}

function parseVisionMessage(msg) {
  const timestamp = asNumber(msg.timestamp_ms);
  if (timestamp == null) return null;
  if (msg.source !== "usb_phone" && msg.source !== "local_sim") return null;
  if (!Array.isArray(msg.global_vector) || msg.global_vector.length !== 20) return null;
  let elixir = null;
  for (let i = 0; i < msg.global_vector.length; i += 1) {
    const n = asNumber(msg.global_vector[i]);
    if (n == null) return null;
    if (i === 0) elixir = n;
  }
  const spatial = decodeF32(msg.spatial_grid_b64, SPATIAL_COUNT);
  if (!spatial || elixir == null) return null;
  return { timestamp, source: msg.source, spatial, elixir };
}

function parsePolicyMessage(msg) {
  const heat = msg.heatmap_8x12;
  if (!Array.isArray(heat) || heat.length !== 8) return null;
  const heatmap = [];
  for (let r = 0; r < 8; r += 1) {
    const row = heat[r];
    if (!Array.isArray(row) || row.length !== 12) return null;
    const out = new Array(12);
    for (let c = 0; c < 12; c += 1) {
      const n = asNumber(row[c]);
      if (n == null) return null;
      out[c] = n;
    }
    heatmap.push(out);
  }

  const zone = parseZone(msg.action_zone_xy);
  if (!zone) return null;

  if (!Array.isArray(msg.top3_plays)) return null;
  const plays = [];
  for (const play of msg.top3_plays.slice(0, 3)) {
    if (!play || typeof play.card !== "string") return null;
    const playZone = parseZone(play.zone);
    const prob = asNumber(play.prob);
    if (!playZone || prob == null) return null;
    plays.push({ card: play.card, zone: playZone, prob });
  }

  const winProb = asNumber(msg.win_prob);
  const enemyElixir = asNumber(msg.est_enemy_elixir);
  const inferenceMs = asNumber(msg.inference_ms);
  const slot = asNumber(msg.action_card_slot);
  const timestamp = asNumber(msg.timestamp_ms);
  if (winProb == null || enemyElixir == null || inferenceMs == null || slot == null || timestamp == null) {
    return null;
  }

  return {
    timestamp,
    slot,
    zone,
    heatmap,
    plays,
    winProb,
    enemyElixir,
    inferenceMs,
  };
}
