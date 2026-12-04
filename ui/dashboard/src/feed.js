// Read-only socket. A slow paint keeps the newest message and drops the rest.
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
      const frame = parsePolicyMessage(raw);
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

function parsePolicyMessage(raw) {
  let msg;
  try {
    msg = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!msg || msg.schema_version !== "1.0.0") return null;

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

  if (!Array.isArray(msg.action_zone_xy) || msg.action_zone_xy.length < 2) return null;
  const x = asNumber(msg.action_zone_xy[0]);
  const y = asNumber(msg.action_zone_xy[1]);
  if (x == null || y == null) return null;

  if (!Array.isArray(msg.top3_plays)) return null;
  const plays = [];
  for (const play of msg.top3_plays.slice(0, 3)) {
    if (!play || typeof play.card !== "string") return null;
    if (!Array.isArray(play.zone) || play.zone.length < 2) return null;
    const px = asNumber(play.zone[0]);
    const py = asNumber(play.zone[1]);
    const prob = asNumber(play.prob);
    if (px == null || py == null || prob == null) return null;
    plays.push({ card: play.card, zone: [px, py], prob });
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
    zone: [x, y],
    heatmap,
    plays,
    winProb,
    enemyElixir,
    inferenceMs,
  };
}
