import { useEffect, useState } from "react";
import { PolicyFeed } from "./feed.js";
import { Arena } from "./Arena.jsx";
import { Rail, WinBar } from "./Rail.jsx";
import { Learning } from "./Learning.jsx";

const WS_URL = new URLSearchParams(window.location.search).get("ws") || "ws://127.0.0.1:8765";

function statusText(status) {
  if (status.state === "live") return "Live";
  if (status.state === "reconnecting") {
    return `Reconnecting in ${(status.delay / 1000).toFixed(1)}s`;
  }
  return "Connecting";
}

export function App() {
  const [frame, setFrame] = useState(null);
  const [status, setStatus] = useState({ state: "connecting", attempt: 0, delay: 0 });
  const [source, setSource] = useState("sim");
  const [tab, setTab] = useState("battle");
  const [history, setHistory] = useState([]);
  const [count, setCount] = useState(0);
  const [hz, setHz] = useState(0);

  useEffect(() => {
    const gaps = [];
    let last = 0;
    const feed = new PolicyFeed(
      WS_URL,
      (next) => {
        const now = performance.now();
        if (last) {
          gaps.push(now - last);
          if (gaps.length > 8) gaps.shift();
          const mean = gaps.reduce((sum, gap) => sum + gap, 0) / gaps.length;
          setHz(1000 / mean);
        }
        last = now;
        setCount((n) => n + 1);
        if (typeof next.inferenceMs === "number") {
          setHistory((h) => (h.length >= 40 ? h.slice(-39) : h.slice()).concat(next.inferenceMs));
        }
        setFrame((prev) => ({ ...(prev || {}), ...next }));
      },
      setStatus,
    );
    feed.start();
    return () => feed.stop();
  }, []);

  return (
    <div className="app">
      <header className="toolbar">
        <div className="brand">Clash AI</div>
        <div className="seg" role="group" aria-label="Source">
          <button
            type="button"
            data-source="sim"
            className={source === "sim" ? "on" : ""}
            aria-pressed={source === "sim"}
            onClick={() => setSource("sim")}
          >
            Local Simulator
          </button>
          <button
            type="button"
            data-source="phone"
            className={source === "phone" ? "on" : ""}
            aria-pressed={source === "phone"}
            onClick={() => setSource("phone")}
          >
            Live USB Phone
          </button>
        </div>
        <div className="seg" role="group" aria-label="View">
          <button
            type="button"
            data-tab="battle"
            className={tab === "battle" ? "on" : ""}
            aria-pressed={tab === "battle"}
            onClick={() => setTab("battle")}
          >
            Battle
          </button>
          <button
            type="button"
            data-tab="learning"
            className={tab === "learning" ? "on" : ""}
            aria-pressed={tab === "learning"}
            onClick={() => setTab("learning")}
          >
            Proof of Learning
          </button>
        </div>
        <div className="spacer" />
        <div className="status">
          <span className={status.state === "live" ? "dot live" : "dot"} />
          <span data-status={status.state}>{statusText(status)}</span>
          <span data-hz={hz.toFixed(2)}>{status.state === "live" ? `${hz.toFixed(1)} Hz` : ""}</span>
          <span data-frames={count}>{count} frames</span>
          <span className="endpoint">{WS_URL.replace("ws://", "")}</span>
        </div>
      </header>
      <main className="stage">
        {tab === "battle" ? (
          <div className="battle">
            <Arena frame={frame} source={source} />
            <WinBar prob={frame ? frame.winProb : null} />
            <Rail frame={frame} history={history} />
          </div>
        ) : (
          <Learning />
        )}
      </main>
    </div>
  );
}
