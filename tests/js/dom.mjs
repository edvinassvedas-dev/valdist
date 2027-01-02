import fs from "node:fs";
import { JSDOM, VirtualConsole } from "jsdom";

const [pagePath, payloadPath, scenario] = process.argv.slice(2);
const { payloads, a, b } = JSON.parse(fs.readFileSync(payloadPath, "utf8"));

const errors = [];
const requests = [];
const holds = new Map();

const keyOf = url => {
  const u = new URL(url, "http://127.0.0.1/");
  const name = u.searchParams.get("name");
  return name ? `${u.pathname}?${name}` : u.pathname;
};

const reply = (key, fail) => {
  const body = payloads[key];
  if (fail || body === undefined) {
    const error = fail ? `held ${key} failed` : `no payload for ${key}`;
    return { ok: false, statusText: error, json: async () => ({ error }) };
  }
  return { ok: true, json: async () => structuredClone(body) };
};

const hold = key => holds.set(key, []);
const release = (key, fail = false) => {
  for (const resolve of holds.get(key)) resolve(reply(key, fail));
  holds.delete(key);
};

const virtualConsole = new VirtualConsole();
virtualConsole.on("jsdomError", e => errors.push(String(e.message ?? e)));
process.on("unhandledRejection", e => errors.push(`unhandled: ${e?.message ?? e}`));

const dom = new JSDOM(fs.readFileSync(pagePath, "utf8"), {
  url: "http://127.0.0.1:8765/",
  runScripts: "dangerously",
  virtualConsole,
  beforeParse(window) {
    window.fetch = async url => {
      const key = keyOf(url);
      requests.push(key);
      if (holds.has(key)) return new Promise(r => holds.get(key).push(r));
      return reply(key, false);
    };
  },
});
const { document, Event } = dom.window;
const $ = sel => document.querySelector(sel);

const settle = async () => {
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 0));
};
const count = key => requests.filter(k => k === key).length;
const open = async name => { $(`#list .item[data-name="${name}"]`).click(); await settle(); };
const tabTo = async t => { $(`.tab[data-tab="${t}"]`).click(); await settle(); };

const scenarios = {
  // The 2026-07-25 defect: listeners stacked on #main, one per render. The run
  // buttons cannot show it, because act()'s `busy` guard drops every extra call.
  async stacked() {
    await open(a);
    for (const t of ["spec", "report", "spec", "report"]) await tabTo(t);
    await tabTo("model");
    const n = count(`/api/model?${a}`);
    return { ok: n === 1, detail: `one click on the model tab sent ${n} requests` };
  },

  async race() {
    await open(a);
    hold(`/api/model?${a}`);
    await tabTo("model");
    await open(b);
    release(`/api/model?${a}`);
    await settle();
    await tabTo("model");
    const n = count(`/api/model?${b}`);
    return { ok: n === 1, detail: `${b}'s model tab sent ${n} requests after ${a}'s answer landed late` };
  },

  async raceError() {
    await open(a);
    hold(`/api/model?${a}`);
    await tabTo("model");
    await open(b);
    release(`/api/model?${a}`, true);
    await settle();
    await tabTo("model");
    const n = count(`/api/model?${b}`);
    const failed = $("#body .banner.err") !== null;
    return {
      ok: n === 1 && !failed,
      detail: `${b}'s model tab sent ${n} requests, failure banner ${failed ? "shown" : "absent"}`,
    };
  },

  async caret() {
    await open(a);
    const input = $("#price");
    input.focus();
    input.value = "12.5";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    await settle();
    const kept = document.activeElement === input && input.isConnected;
    return { ok: kept, detail: `focus after typing a price: ${document.activeElement?.id || document.activeElement?.tagName}` };
  },

  async slider() {
    const openAll = async () => { $("#list [data-portfolio]").click(); await settle(); };
    const drawn = () => document.querySelectorAll(".pf-row").length;
    await openAll();
    const input = $("#pf-min-p");
    const before = drawn();
    input.value = "1";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    await settle();
    const kept = input.isConnected;
    const label = $("#pf-min-p-val").textContent;
    const after = drawn();
    const want = payloads["/api/portfolio"].portfolio.filter(r => r.p_undervalued >= 1).length;
    await open(a);
    await openAll();
    const restored = $("#pf-min-p").value;
    return {
      ok: kept && before === 2 && after === want && label === "1.00" && restored === "1",
      detail: `slider kept ${kept}, rows ${before} -> ${after} (want ${want}), label ${label}, on return ${restored}`,
    };
  },

  async compareSelect() {
    await open(a);
    const sel = $("#cmp");
    sel.value = b;
    sel.dispatchEvent(new Event("change", { bubbles: true }));
    await settle();
    const now = $("#cmp");
    const button = $('button[data-act="compare"]');
    const rebuilt = now !== sel;
    return {
      ok: rebuilt && now.value === b && !button.disabled,
      detail: `select rebuilt ${rebuilt}, value ${JSON.stringify(now.value)}, Compare ${button.disabled ? "disabled" : "enabled"}`,
    };
  },
};

await settle();
const booted = $(`#list .item[data-name="${a}"]`) !== null && $(`#list .item[data-name="${b}"]`) !== null;
const result = booted
  ? await scenarios[scenario]()
  : { ok: false, detail: "the page did not boot: no list items for the two analyses" };
process.stdout.write(JSON.stringify({ ...result, booted, errors }));
process.exit(0);
