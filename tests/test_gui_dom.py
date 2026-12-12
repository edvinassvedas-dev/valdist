"""The viewer's event wiring, dispatched in jsdom against the real page [gui/, no anchor].

`tests/test_gui_render.py` checks what the render functions return and anchor 20
checks where listeners are bound; neither dispatches an event. These cases do,
with `fetch` answered from real `gui.server` payloads and held where a case needs
a response to land late. Each case also runs against a copy of the page with its
own defect planted, and must fail there without a page error: a scenario that
cannot fail, or that fails only because the page crashed, proves nothing.

jsdom is not a browser. It does not lay out, and a dispatched event performs no
default action, so nothing here can see a keystroke typing or an Enter
submitting.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX = REPO_ROOT / "gui" / "index.html"
JS_DIR = REPO_ROOT / "tests" / "js"
DRIVER = JS_DIR / "dom.mjs"

#: scenario -> the defect it must catch, as (text on the page, replacement).
PLANTED = {
    "stacked": (
        "function render() {\n  if (!current) return;\n",
        "function render() {\n  if (!current) return;\n  wireMain();\n",
    ),
    "race": (
        "if (want === current) cache.model = d;",
        "cache.model = d;",
    ),
    "raceError": (
        "catch (err) { if (want === current) cache.modelError = err.message; }",
        "catch (err) { cache.modelError = err.message; }",
    ),
    "caret": (
        'if (e.target.id === "price") priceOverride = e.target.value;',
        'if (e.target.id === "price") { priceOverride = e.target.value; render(); }',
    ),
    "compareSelect": (
        '${compareWith === n ? " selected" : ""}',
        "",
    ),
    "keyTab": (
        "  if (!el.isConnected) [...document.querySelectorAll(KEYED)]"
        ".find(x => twinKey(x) === k)?.focus();\n",
        "",
    ),
    "keyItem": (
        "  if (!el.matches(KEYED)) return;\n  e.preventDefault();\n",
        "  if (!el.matches(KEYED)) return;\n",
    ),
    "keyPortfolio": (
        'const KEYED = ".tab, .item, .pf-row";',
        'const KEYED = ".tab, .item";',
    ),
    "keyCheckbox": (
        "  const el = e.target;\n  if (!el.matches(KEYED)) return;\n",
        "  const el = e.target.closest(KEYED);\n  if (!el) return;\n",
    ),
}


def _node() -> str:
    exe = shutil.which("node")
    assert exe, "node is required: these cases dispatch events at gui/index.html"
    assert (JS_DIR / "node_modules" / "jsdom").is_dir(), (
        "jsdom is not installed. Run `npm ci --prefix tests/js` once; skipping "
        "here would report coverage this suite does not have."
    )
    return exe


@pytest.fixture(scope="module")
def payloads(tmp_path_factory) -> pathlib.Path:
    from gui.server import (
        do_model,
        do_portfolio,
        do_validate,
        list_analyses,
        quote_freshness,
        read_analysis,
    )

    analyses = list_analyses()
    assert len(analyses) >= 2, "the race cases need two analyses to switch between"
    a, b = analyses[0]["name"], analyses[1]["name"]
    table = {
        "/api/analyses": {"analyses": analyses, "quotes": quote_freshness()},
        # Run, not cache-only: only a row that ran is drawn as a clickable .pf-row.
        "/api/portfolio": do_portfolio(run=True, names=[a, b]),
    }
    for name in (a, b):
        table[f"/api/analysis?{name}"] = read_analysis(name)
        table[f"/api/model?{name}"] = do_model(name)
        table[f"/api/validate?{name}"] = do_validate(name)
    out = tmp_path_factory.mktemp("dom") / "payloads.json"
    out.write_text(json.dumps({"payloads": table, "a": a, "b": b}), encoding="utf-8")
    return out


def _run(page: str, payloads: pathlib.Path, scenario: str, tmp_path) -> dict:
    html = tmp_path / "index.html"
    html.write_text(page, encoding="utf-8")
    done = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [_node(), str(DRIVER), str(html), str(payloads), scenario],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=JS_DIR,
    )
    assert done.returncode == 0, f"{scenario} crashed the driver:\n{done.stderr}"
    result = json.loads(done.stdout)
    assert result["booted"], result["detail"]
    return result


@pytest.mark.parametrize("scenario", PLANTED)
def test_wiring_holds_on_the_real_page(scenario, payloads, tmp_path) -> None:
    result = _run(INDEX.read_text(encoding="utf-8"), payloads, scenario, tmp_path)
    assert not result["errors"], f"the page threw: {result['errors']}"
    assert result["ok"], result["detail"]


@pytest.mark.parametrize("scenario", PLANTED)
def test_wiring_case_catches_its_planted_defect(scenario, payloads, tmp_path) -> None:
    old, new = PLANTED[scenario]
    page = INDEX.read_text(encoding="utf-8")
    assert page.count(old) == 1, (
        f"the {scenario} defect is planted by replacing text that now occurs "
        f"{page.count(old)} times in gui/index.html; update PLANTED"
    )
    result = _run(page.replace(old, new), payloads, scenario, tmp_path)
    assert not result["errors"], (
        f"the planted {scenario} defect crashed the page instead: {result['errors']}"
    )
    assert not result["ok"], (
        f"{scenario} passed with its defect planted, so it cannot catch it: {result['detail']}"
    )
