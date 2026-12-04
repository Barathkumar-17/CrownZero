# Dashboard

Read-only view of the `policy_to_executor_and_ui` stream defined in `contracts/state_schema.json`.

`heatmap_8x12` is 8 rows by 12 columns. `action_zone_xy` and each play `zone` are `[column, row]`.

## Run

```bash
python3 tools/mock_ws.py
npm install
npm run dev
```

Open http://127.0.0.1:5173. The page connects to `ws://127.0.0.1:8765`.

The mock is for local checks. It sends the contract at 2 Hz. It is not the policy server.

If the socket closes, the page waits and retries. It never sends a message. A closed or slow page does not stall the sender.

`npm run build` writes a local `dist/`. Nothing in the page is loaded from a CDN.

## Proof of Learning

Curves load from `public/learning/metrics.json`. Each run needs `name`, `loss`, `reward`, and `win_rate` arrays. Open local metrics reads another JSON file from disk.

Clips play from `public/learning/epoch1.mp4` and `public/learning/final.mp4`. Open local clip replaces either side with a file on disk. The bundled clips are stand-ins so the players work before real recordings are there.

The phone control draws the same arena inside a phone frame. The stream has no pixels, so both sources paint the board from the policy message and lay the heatmap on top.
