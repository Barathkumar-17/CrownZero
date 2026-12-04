function clamp(n, lo, hi) {
  return Math.min(hi, Math.max(lo, n));
}

export function WinBar({ prob }) {
  const known = prob != null && Number.isFinite(prob);
  const p = known ? clamp(prob, 0, 1) : 0.5;
  return (
    <div className="eval" aria-label={known ? `Win probability ${(p * 100).toFixed(1)} percent` : "Win probability"}>
      <div className="enemy" style={{ flex: `${1 - p} 1 0` }} />
      <div className="ally" style={{ flex: `${p} 1 0` }} />
    </div>
  );
}

function Spark({ values }) {
  const w = 240;
  const h = 40;
  if (values.length < 2) {
    return <svg className="spark" viewBox={`0 0 ${w} ${h}`} />;
  }
  const cap = Math.max(15, ...values);
  const d = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - (clamp(v, 0, cap) / cap) * (h - 2) - 1;
      return `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const budgetY = h - (15 / cap) * (h - 2) - 1;
  const hot = values[values.length - 1] > 15;
  return (
    <svg className={hot ? "spark hot" : "spark"} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
      <line x1="0" x2={w} y1={budgetY} y2={budgetY} />
      <path d={d} />
    </svg>
  );
}

function finiteOrNull(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function Rail({ frame, history }) {
  const winRaw = frame ? finiteOrNull(frame.winProb) : null;
  const win = winRaw == null ? null : clamp(winRaw, 0, 1);
  const elixirRaw = frame ? finiteOrNull(frame.enemyElixir) : null;
  const elixir = elixirRaw == null ? null : clamp(elixirRaw, 0, 10);
  const ms = frame ? finiteOrNull(frame.inferenceMs) : null;
  const hot = ms != null && ms > 15;

  return (
    <aside className="rail">
      <section className="card">
        <header>
          <h2>Win probability</h2>
          <strong>{win == null ? "–" : `${(win * 100).toFixed(1)}%`}</strong>
        </header>
        <p className="sub">
          {win == null
            ? "Waiting"
            : `Ally ${(win * 100).toFixed(1)}% · Enemy ${((1 - win) * 100).toFixed(1)}%`}
        </p>
      </section>

      <section className="card">
        <header>
          <h2>Estimated enemy elixir</h2>
          <strong>{elixir == null ? "–" : elixir.toFixed(1)}</strong>
        </header>
        <div className="meter" aria-hidden="true">
          <span style={{ width: elixir == null ? "0%" : `${(elixir / 10) * 100}%` }} />
        </div>
        <div className="ticks">
          <span>0</span>
          <span>5</span>
          <span>10</span>
        </div>
      </section>

      <section className="card">
        <header>
          <h2>Top 3 plays</h2>
        </header>
        {frame && Array.isArray(frame.plays) && frame.plays.length > 0 ? (
          <ol className="plays">
            {frame.plays.map((play, i) => (
              <li key={`${play.card}-${i}`}>
                <span className="rank">{i + 1}</span>
                <span className="card-name">{play.card}</span>
                <span className="zone">
                  {Math.round(play.zone[0])}, {Math.round(play.zone[1])}
                </span>
                <span className="prob">{Math.round(play.prob * 100)}%</span>
              </li>
            ))}
          </ol>
        ) : (
          <p className="sub">No plays in this frame</p>
        )}
      </section>

      <section className="card latency">
        <header>
          <h2>Inference</h2>
          <strong className={ms == null ? "" : hot ? "hot" : "ok"}>
            {ms == null ? "–" : ms.toFixed(1)}
            <small> ms</small>
          </strong>
        </header>
        <Spark values={history} />
        <p className="sub">Budget line at 15 ms</p>
      </section>
    </aside>
  );
}
