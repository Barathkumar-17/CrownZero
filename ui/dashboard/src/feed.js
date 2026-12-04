import { useEffect, useRef, useState } from 'react'

/* Read-only client for the Policy Server broadcast (contracts/state_schema.json,
   runtime_message_contract). It never writes game state and never waits on the
   server: if the socket drops we keep the last frame on screen and retry. */

export const DECK = [
  { id: 0, key: 'knight', name: 'Knight', cost: 3 },
  { id: 1, key: 'archers', name: 'Archers', cost: 3 },
  { id: 2, key: 'giant', name: 'Giant', cost: 5 },
  { id: 3, key: 'musketeer', name: 'Musketeer', cost: 4 },
  { id: 4, key: 'valkyrie', name: 'Valkyrie', cost: 4 },
  { id: 5, key: 'minions', name: 'Minions', cost: 3 },
  { id: 6, key: 'fireball', name: 'Fireball', cost: 4 },
  { id: 7, key: 'arrows', name: 'Arrows', cost: 3 },
]
const BY_NAME = Object.fromEntries(DECK.map((c) => [c.key, c]))
export const cardByName = (n) => BY_NAME[String(n).toLowerCase()] || { key: null, name: String(n), cost: 0 }

export const SPATIAL = { c: 14, h: 16, w: 12 }
// channel -> troop art (tank, swarm, ranged, air, building-targeter); buildings (5 / 11) are drawn by the tower layer
const CH_TROOP = ['knight', 'archers', 'musketeer', 'minions', 'giant']
const CH_KIND = [0, 1, 2, 3, 4, null, 0, 1, 2, 3, 4, null]

function b64ToFloat32(b64) {
  const bin = atob(b64)
  const buf = new ArrayBuffer(bin.length)
  const u8 = new Uint8Array(buf)
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i)
  return new Float32Array(buf)
}

// grid tower cells in the mock/extractor: enemy L, R, king then ally L, R, king
const TOWER_CELLS = { eL: [1, 2], eR: [1, 9], eK: [0, 5], aL: [14, 2], aR: [14, 9], aK: [15, 5] }

export function decodeBoard(vision) {
  const out = { units: [], towers: null }
  if (!vision?.spatial_grid_b64) return out
  let g
  try { g = b64ToFloat32(vision.spatial_grid_b64) } catch { return out }
  if (g.length !== SPATIAL.c * SPATIAL.h * SPATIAL.w) return out
  const at = (ch, r, c) => g[(ch * SPATIAL.h + r) * SPATIAL.w + c]
  for (let ch = 0; ch < 12; ch++) {
    const kind = CH_KIND[ch]
    if (kind === null) continue
    for (let r = 0; r < SPATIAL.h; r++)
      for (let c = 0; c < SPATIAL.w; c++) {
        const hp = at(ch, r, c)
        if (hp > 0.001) out.units.push({ id: `${ch}-${r}-${c}`, x: (c + 0.5) * 10, y: (r + 0.5) * 10, team: ch < 6 ? 'a' : 'e', key: CH_TROOP[kind], hp })
      }
  }
  out.towers = Object.fromEntries(Object.entries(TOWER_CELLS).map(([k, [r, c]]) => [k, at(12, r, c)]))
  return out
}

const DEFAULT_URL = 'ws://127.0.0.1:8765'
export function feedUrl() {
  const q = new URLSearchParams(location.search).get('ws')
  return q || DEFAULT_URL
}

export function useFeed() {
  const [frame, setFrame] = useState(null) // { policy, vision, board, at }
  const [status, setStatus] = useState('connecting') // connecting | live | stale | offline
  const [lat, setLat] = useState([])
  const [hist, setHist] = useState({ win: [], mine: [], enemy: [], log: [] })
  const [hz, setHz] = useState(0)
  const [frames, setFrames] = useState(0)
  const sock = useRef(null)
  const last = useRef(0)
  const stamps = useRef([])

  useEffect(() => {
    let alive = true
    let timer = null
    let attempt = 0
    const open = () => {
      if (!alive) return
      let ws
      try { ws = new WebSocket(feedUrl()) } catch { timer = setTimeout(open, 1500); return }
      sock.current = ws
      ws.onopen = () => { attempt = 0; setStatus('stale') }
      ws.onmessage = (ev) => {
        let msg
        try { msg = JSON.parse(ev.data) } catch { return }
        const policy = msg.policy_to_executor_and_ui
        if (!policy) return
        const now = performance.now()
        last.current = now
        stamps.current = [...stamps.current.filter((t) => now - t < 4000), now]
        const board = decodeBoard(msg.vision_to_policy)
        setFrame({ policy, vision: msg.vision_to_policy, board, at: now })
        setLat((h) => [...h.slice(-59), Number(policy.inference_ms) || 0])
        const g = msg.vision_to_policy?.global_vector
        setHist((h) => {
          const log = policy.action_card_slot > 0 && (!h.log.length || h.log[0].t !== policy.timestamp_ms)
            ? [{ t: policy.timestamp_ms, slot: policy.action_card_slot, zone: policy.action_zone_xy, card: g ? DECK[g[3 + policy.action_card_slot]]?.name : null }, ...h.log].slice(0, 8)
            : h.log
          return {
            win: [...h.win.slice(-59), policy.win_prob],
            mine: [...h.mine.slice(-59), g ? g[0] * 10 : 0],
            enemy: [...h.enemy.slice(-59), policy.est_enemy_elixir],
            log,
          }
        })
        setFrames((n) => n + 1)
        setStatus('live')
      }
      ws.onclose = () => {
        if (!alive) return
        setStatus('offline')
        attempt += 1
        timer = setTimeout(open, Math.min(4000, 400 * attempt))
      }
      ws.onerror = () => { try { ws.close() } catch { /* ignore */ } }
    }
    open()
    const watch = setInterval(() => {
      const now = performance.now()
      if (last.current && now - last.current > 2500) setStatus((s) => (s === 'live' ? 'stale' : s))
      const n = stamps.current.filter((t) => now - t < 4000).length
      setHz(n / 4)
    }, 500)
    return () => { alive = false; clearTimeout(timer); clearInterval(watch); try { sock.current?.close() } catch { /* ignore */ } }
  }, [])

  // fire-and-forget: tells the policy side which source to read. Never awaited.
  const requestSource = (source) => {
    try {
      if (sock.current?.readyState === WebSocket.OPEN) sock.current.send(JSON.stringify({ type: 'set_source', source }))
    } catch { /* ignore */ }
  }
  return { frame, status, lat, hist, hz, frames, requestSource }
}
