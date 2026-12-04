# Dashboard

View of the match stream, with a source switch. React and Vite. Charts are drawn in the page. No font or script is loaded from a CDN.

The page reads states from the orchestrator on `ws://127.0.0.1:8765` and actions from the policy server on `ws://127.0.0.1:8766`. `?ws=` and `?actions=` override them. If a socket closes, it waits and retries. The only message it sends is the source switch. A slow paint keeps the newest frame and drops the rest, so a stuck page does not stall the sender.

`python -m contracts.validators --mock-publish` sends `vision_to_policy` frames at 2 Hz. The board is 8×12. Each cell folds two rows of the `[14, 16, 12]` grid. Light marks are ally units. Blue marks are enemy units. The number under the board is elixir from the global vector.

A `policy_to_executor_and_ui` message fills the rest. Schema 1.0.0 and 1.1.0 are accepted. `heatmap_8x12` is 8 rows by 12 columns and is drawn over the board, scaled to its hottest tile. `action_zone_xy` and each play `zone` are `[row, col]`, row 0 at the enemy end. The right side shows win probability, estimated enemy elixir, the top 3 plays, and inference latency in milliseconds. The mock publisher does not send those fields.

The toolbar asks the orchestrator for the simulator or the phone by sending `{"source": "local_sim"}` or `{"source": "usb_phone"}`. A button lights up only once states from that source arrive. After 3 s without states the board clears and the toolbar says so. The stream has no pixels. Proof of Learning reads `public/learning/metrics.json` (or a JSON file you pick) and plays Epoch 1 and Final side by side.

## Run

From the repo root:

```bash
python -m serve.orchestrator --source local_sim
python -m serve.policy_server --model policy.pt
```

`python -m contracts.validators --mock-publish` can stand in for the orchestrator, but it cannot switch source.

From `ui/dashboard`:

```bash
npm install
npm run dev
```

Open http://127.0.0.1:5173.

`npm run build` writes a local `dist/`. `npm test` checks the message parsing.

## Proof of Learning

Curves load from `public/learning/metrics.json`. Each run needs `name`, `loss`, `reward`, and `win_rate` arrays. Open local metrics reads another JSON file from disk. The bundled file is made-up sample data: `"sample": true` in it puts a notice on the page. Replace the file with a real export, without that key, once a model has been trained.

Clips play from `public/learning/epoch1.mp4` and `public/learning/final.mp4`. Open local clip replaces either side with a file on disk. The bundled clips are stand-ins until real recordings exist, and are labelled so. Remove `standIn` in `src/Learning.jsx` when you replace them.
