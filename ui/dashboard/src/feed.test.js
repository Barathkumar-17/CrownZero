import assert from "node:assert/strict";
import test from "node:test";
import { PolicyFeed, parseMessage, zoneCenter, zoneText } from "./feed.js";

const heat = Array.from({ length: 8 }, () => Array(12).fill(0));
const action = (extra) =>
  JSON.stringify({
    schema_version: "1.1.0", timestamp_ms: 1, action_card_slot: 2, action_zone_xy: [5, 11], heatmap_8x12: heat,
    top3_plays: [{ card: "knight", zone: [7, 10], prob: 0.5 }], win_prob: 0.5, est_enemy_elixir: 4, inference_ms: 1, ...extra,
  });

test("zones are [row, col]", () => {
  const msg = parseMessage(action());
  assert.deepEqual([msg.zone, msg.plays[0].zone], [[5, 11], [7, 10]]); // both are out of range as [col, row]
  assert.deepEqual(zoneCenter(msg.zone, 10, 100), { x: 115, y: 550 });
  assert.equal(zoneText(msg.zone), "row 5, col 11");
  assert.equal(parseMessage(action({ action_zone_xy: [11, 5] })), null);
  assert.equal(parseMessage(action({ top3_plays: [{ card: "knight", zone: [8, 0], prob: 0.5 }] })), null);
});

test("schema 1.0.0 and 1.1.0 are accepted, others are not", () => {
  for (const v of ["1.0.0", "1.1.0"]) assert.ok(parseMessage(action({ schema_version: v })), v);
  assert.equal(parseMessage(action({ schema_version: "2.0.0" })), null);
});

test("a state keeps the source it reports", () => {
  const state = {
    schema_version: "1.1.0", timestamp_ms: 1, source: "usb_phone", global_vector: Array(20).fill(0.5),
    spatial_grid_b64: Buffer.from(new Float32Array(14 * 16 * 12).buffer).toString("base64"),
  };
  assert.equal(parseMessage(JSON.stringify(state)).source, "usb_phone");
  assert.equal(parseMessage(JSON.stringify({ ...state, source: "phone" })), null);
});

test("the source switch is sent only on an open socket", () => {
  const feed = new PolicyFeed("ws://x", () => {}, () => {});
  assert.equal(feed.send({ source: "local_sim" }), false);
  const sent = [];
  feed.ws = { readyState: WebSocket.OPEN, send: (m) => sent.push(m) };
  assert.equal(feed.send({ source: "local_sim" }), true);
  assert.deepEqual(sent, ['{"source":"local_sim"}']);
});
