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
const press = (el, key) =>
  el.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
const describe = el => el?.dataset?.tab ?? el?.dataset?.name ?? el?.dataset?.open ?? (el?.id || el?.tagName);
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

  async keyTab() {
    await open(a);
    const tab = $('.tab[data-tab="spec"]');
    tab.focus();
    press(tab, "Enter");
    await settle();
    const now = $('.tab[data-tab="spec"]');
    const opened = now.classList.contains("active") && now.getAttribute("aria-selected") === "true";
    const focused = document.activeElement === now;
    return {
      ok: opened && focused,
      detail: `Enter on the spec tab: ${opened ? "opened" : "not opened"}, focus on ${describe(document.activeElement)}`,
    };
  },

  async keyItem() {
    const row = $(`#list .item[data-name="${b}"]`);
    row.focus();
    const scrolls = press(row, " ");
    await settle();
    const opened = count(`/api/analysis?${b}`) === 1;
    const focused = document.activeElement === $(`#list .item[data-name="${b}"]`);
    return {
      ok: opened && focused && !scrolls,
      detail: `Space on ${b}'s row: ${opened ? "opened" : "not opened"}, focus on ${
        describe(document.activeElement)}, page scroll ${scrolls ? "not prevented" : "prevented"}`,
    };
  },

  async keyPortfolio() {
    const all = $("#list .item[data-portfolio]");
    all.focus();
    press(all, "Enter");
    await settle();
    const row = $(`.pf-row[data-open="${b}"]`);
    if (!row) return { ok: false, detail: "Enter on All analyses did not open the table" };
    row.focus();
    const focusable = document.activeElement === row;
    press(row, "Enter");
    await settle();
    const opened = count(`/api/analysis?${b}`) === 1;
    return {
      ok: focusable && opened,
      detail: `portfolio row ${focusable ? "focusable" : "not focusable"}, Enter ${opened ? "opened" : "did not open"} ${b}`,
    };
  },

  async keyCheckbox() {
    const box = $(`#list .item[data-name="${b}"] .pick`);
    box.focus();
    press(box, " ");
    press(box, "Enter");
    await settle();
    const n = count(`/api/analysis?${b}`);
    return { ok: n === 0, detail: `Space and Enter on ${b}'s checkbox sent ${n} analysis requests` };
  },
};

await settle();
const booted = $(`#list .item[data-name="${a}"]`) !== null && $(`#list .item[data-name="${b}"]`) !== null;
const result = booted
  ? await scenarios[scenario]()
  : { ok: false, detail: "the page did not boot: no list items for the two analyses" };
process.stdout.write(JSON.stringify({ ...result, booted, errors }));
process.exit(0);
