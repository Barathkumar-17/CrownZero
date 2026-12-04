import { useEffect, useRef, useState } from 'react'
import { asset } from '../util.js'

/* Proof of learning. Reads ./proof/metrics.json (exported from W&B, served from
   disk — no network). Shape:
   { "loss": [[step, v], ...], "reward": [[step, v], ...], "win_rate": [[step, v], ...],
     "clips": { "epoch1": "proof/epoch1.mp4", "final": "proof/final.mp4" } }          */

const CURVES = [['loss', 'Loss', '--violet-300'], ['reward', 'Mean reward', '--violet-300'], ['win_rate', 'Win rate', '--violet-300']]

function fmt(v, key) { return key === 'win_rate' ? `${(v * 100).toFixed(1)}%` : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3) }

function Curve({ id, title, color, data }) {
  const W = 400, H = 150, P = 6
  if (!data?.length) return <div className="lvl3"><div className="t-overline c">{title}</div><div className="t-data" style={{ color: 'var(--text-quiet)', marginTop: 24 }}>No data</div></div>
  const xs = data.map((d) => d[0]), ys = data.map((d) => d[1])
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
  const sx = (x) => P + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * P)
  const sy = (y) => H - P - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * P)
  const pts = data.map((d) => `${sx(d[0]).toFixed(1)},${sy(d[1]).toFixed(1)}`).join(' ')
  const last = data[data.length - 1]
  return (
    <div className="lvl3">
      <div className="hd"><span className="t-overline c">{title}</span><span className="t-data" style={{ color: 'var(--text-quiet)' }}>step {last[0]}</span></div>
      <div className="lat"><span className="big">{fmt(last[1], id)}</span></div>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ width: '100%', height: 150, marginTop: 12, display: 'block' }}>
        <defs><linearGradient id={`f-${id}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={`var(${color})`} stopOpacity=".22" /><stop offset="1" stopColor={`var(${color})`} stopOpacity="0" /></linearGradient></defs>
        <polygon points={`${sx(x0)},${H} ${pts} ${sx(x1)},${H}`} fill={`url(#f-${id})`} />
        <polyline points={pts} fill="none" stroke={`var(${color})`} strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
      </svg>
    </div>
  )
}

/* scripts/run_all_ablations.py writes learning/metrics.json as { runs: [{ name, loss, reward, win_rate }] },
   one value per evaluation. Show the last run (the final league ablation). */
function fromRuns(j) {
  const run = j?.runs?.[j.runs.length - 1]
  if (!run) return null
  const pts = (a) => (a || []).map((v, i) => [i, v])
  return { name: run.name, loss: pts(run.loss), reward: pts(run.reward), win_rate: pts(run.win_rate),
    clips: { epoch1: 'learning/epoch1.mp4', final: 'learning/final.mp4' } }
}

function Clips({ clips }) {
  const a = useRef(null), b = useRef(null)
  const [playing, setPlaying] = useState(false)
  const toggle = () => {
    const vs = [a.current, b.current].filter(Boolean)
    if (playing) vs.forEach((v) => v.pause())
    else vs.forEach((v) => v.play().catch(() => {}))
    setPlaying(!playing)
  }
  const restart = () => { [a.current, b.current].forEach((v) => { if (v) v.currentTime = 0 }) }
  const Pane = ({ label, src, r }) => (
    <figure style={{ margin: 0 }}>
      <div className="t-overline c" style={{ marginBottom: 10 }}>{label}</div>
      {src
        ? <video ref={r} src={asset(src)} muted loop playsInline preload="metadata" style={{ width: '100%', borderRadius: 'var(--radius-lg)', background: 'var(--bg-inset)', display: 'block', aspectRatio: '16 / 10', maxHeight: '38vh', objectFit: 'contain' }} />
        : <div style={{ aspectRatio: '16 / 10', maxHeight: '38vh', borderRadius: 'var(--radius-lg)', background: 'var(--bg-inset)', display: 'grid', placeItems: 'center', color: 'var(--text-quiet)' }} className="t-data">Clip not exported yet</div>}
    </figure>
  )
  return (
    <div className="lvl2">
      <div className="hd"><span className="t-overline c">Epoch 1 vs final</span>
        <span className="seg" style={{ padding: 3 }}><button onClick={toggle} aria-pressed="false">{playing ? 'Pause' : 'Play both'}</button><button onClick={restart} aria-pressed="false">Restart</button></span></div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-5)', marginTop: 'var(--space-4)' }}>
        <Pane label="Epoch 1" src={clips?.epoch1} r={a} />
        <Pane label="Final" src={clips?.final} r={b} />
      </div>
    </div>
  )
}

export default function Proof() {
  const [m, setM] = useState(undefined)
  useEffect(() => {
    let live = true
    const get = (u) => fetch(asset(u), { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null))
    get('learning/metrics.json').then((j) => fromRuns(j) || get('proof/metrics.json')).then((j) => live && setM(j)).catch(() => live && setM(null))
    return () => { live = false }
  }, [])
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--pane-gap)', padding: '4px 28px 48px', maxWidth: 960, margin: '0 auto' }}>
      {m === null && <div className="lvl3 t-data" style={{ color: 'var(--text-tertiary)' }}>No training metrics found. Run <code>scripts/run_all_ablations.py</code> to write <code>ui/dashboard/public/learning/metrics.json</code>.</div>}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 'var(--pane-gap)' }}>
        {CURVES.map(([id, title, color]) => <Curve key={id} id={id} title={title} color={color} data={m?.[id]} />)}
      </div>
      <Clips clips={m?.clips} />
    </div>
  )
}
