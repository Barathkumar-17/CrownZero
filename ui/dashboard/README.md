# Dashboard

Read-only view of the match stream. React and Vite. Charts are drawn in the page. No font or script is loaded from a CDN.

The page connects to `ws://127.0.0.1:8765` and only reads. If the socket closes, it waits and retries. It never sends a message. A slow paint keeps the newest frame and drops the rest, so a stuck page does not stall the sender.

`python -m contracts.validators --mock-publish` sends `vision_to_policy` frames at 2 Hz. The board is 8×12. Each cell folds two rows of the `[14, 16, 12]` grid. Light marks are ally units. Blue marks are enemy units. The number under the board is elixir from the global vector.

A `policy_to_executor_and_ui` message on the same socket fills the rest. `heatmap_8x12` is 8 rows by 12 columns and is drawn over the board. `action_zone_xy` and each play `zone` are `[column, row]`. The right side shows win probability, estimated enemy elixir, the top 3 plays, and inference latency in milliseconds. The mock publisher does not send those fields.

The toolbar switches the board between the simulator view and a phone frame. Both views use the same stream. The stream has no pixels. Proof of Learning reads `public/learning/metrics.json` (or a JSON file you pick) and plays Epoch 1 and Final side by side.

## Run

From the repo root:

```bash
python -m contracts.validators --mock-publish
```

From `ui/dashboard`:

```bash
npm install
npm run dev
```

Open http://127.0.0.1:5173.

`npm run build` writes a local `dist/`.

## Proof of Learning

Curves load from `public/learning/metrics.json`. Each run needs `name`, `loss`, `reward`, and `win_rate` arrays. Open local metrics reads another JSON file from disk.

Clips play from `public/learning/epoch1.mp4` and `public/learning/final.mp4`. Open local clip replaces either side with a file on disk. The bundled clips are stand-ins until real recordings exist.
