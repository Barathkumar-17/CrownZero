import { useEffect, useRef, useState } from "react";
import { PolicyFeed, SOURCE_NAMES } from "./feed.js";
import { Arena } from "./Arena.jsx";
import { Rail, WinBar } from "./Rail.jsx";
import { Learning } from "./Learning.jsx";

const params = new URLSearchParams(window.location.search);
const STATE_URL = params.get("ws") || "ws://127.0.0.1:8765"; // orchestrator: states out, source switch in
const ACTION_URL = params.get("actions") || "ws://127.0.0.1:8766"; // policy server
const SILENT_MS = 3000;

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
  const [actionStatus, setActionStatus] = useState({ state: "connecting" });
  const [wanted, setWanted] = useState(null); // asked for, not yet seen in a state
  const [silent, setSilent] = useState(false);
  const stateFeed = useRef(null);
  const [tab, setTab] = useState("battle");
  const [history, setHistory] = useState([]);
  const [count, setCount] = useState(0);
  const [hz, setHz] = useState(0);

  useEffect(() => {
    const gaps = [];
    let last = 0;
    let quiet = null;
    const listen = () => {
      clearTimeout(quiet);
      setSilent(false);
      quiet = setTimeout(() => {
        gaps.length = 0;
        last = 0;
        setHz(0);
        setSilent(true);
        setFrame(null); // never leave an old board up as if it were live
      }, SILENT_MS);
    };
    const onFrame = (next) => {
      if (next.source) {
        listen();
        setWanted((w) => (w === next.source ? null : w));
        const now = performance.now();
        if (last) {
          gaps.push(now - last);
          if (gaps.length > 8) gaps.shift();
          const mean = gaps.reduce((sum, gap) => sum + gap, 0) / gaps.length;
          setHz(1000 / mean);
        }
        last = now;
        setCount((n) => n + 1);
      }
      if (typeof next.inferenceMs === "number") {
        setHistory((h) => (h.length >= 40 ? h.slice(-39) : h.slice()).concat(next.inferenceMs));
      }
      setFrame((prev) => ({ ...(prev || {}), ...next }));
    };
    const states = new PolicyFeed(STATE_URL, onFrame, setStatus);
    const actions = new PolicyFeed(ACTION_URL, onFrame, setActionStatus);
    stateFeed.current = states;
    listen();
    states.start();
    actions.start();
    return () => {
      clearTimeout(quiet);
      states.stop();
      actions.stop();
    };
  }, []);

  const source = (frame && frame.source) || null; // what the orchestrator says it is sending
  const shown = source || wanted;

  function switchTo(name) {
    if (stateFeed.current && stateFeed.current.send({ source: name })) setWanted(name === source ? null : name);
  }

  let note = "";
  if (status.state === "live") {
    if (wanted) {
      note = silent ? `No frames from ${SOURCE_NAMES[wanted]}. Check the orchestrator.` : `Switching to ${SOURCE_NAMES[wanted]}`;
    } else if (silent) note = "No frames. Check the orchestrator.";
    else if (actionStatus.state !== "live") note = "Policy server offline";
  }

  return (
    <div className="app">
      <header className="toolbar">
        <div className="brand">CrownZero</div>
        <div className="seg" role="group" aria-label="Source">
          {Object.entries(SOURCE_NAMES).map(([name, label]) => (
            <button
              key={name}
              type="button"
              data-source={name}
              className={source === name ? "on" : ""}
              aria-pressed={source === name}
              disabled={status.state !== "live"}
              onClick={() => switchTo(name)}
            >
              {label}
            </button>
          ))}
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
          <span className={status.state === "live" && !silent ? "dot live" : "dot"} />
          <span data-status={status.state}>{status.state === "live" && silent ? "Connected" : statusText(status)}</span>
          <span data-hz={hz.toFixed(2)}>{status.state === "live" ? `${hz.toFixed(1)} Hz` : ""}</span>
          <span data-frames={count}>{count} frames</span>
          <span className="endpoint">{STATE_URL.replace("ws://", "")}</span>
          <span className="alert" role="status">{note}</span>
        </div>
      </header>
      <main className="stage">
        {tab === "battle" ? (
          <div className="battle">
            <Arena frame={frame} source={shown} />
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
