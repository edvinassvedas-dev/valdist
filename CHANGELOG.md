# Changelog

## 2026-12-13

### Removed

- The changelog no longer states the test count. The README still does, and the test suite still checks it.

## 2026-12-12

### Added

- Viewer event-wiring tests: clicks, typing and late `/api/model` answers dispatched at the real page in jsdom, each case also run against its own planted defect. Planting the 2026-07-25 stacked-listener bug sends 48 requests from one tab click; test-only dependency, pinned in `tests/js/`.

## 2026-10-31

### Changed

- CI installs from a hashed `uv.lock` on Python 3.11 and 3.14, with actions pinned by commit.

### Fixed

- Viewer: an impossible date in a folder name no longer stops it starting.
- Viewer: refuses a non-loopback `Host`, which blocks DNS rebinding.
- Viewer: binds loopback only, and a 500 no longer returns error details.
- Specs: an unknown key, a repeated key, and a value that only coerces to a number are now refused.

## 2026-10-25

### Added

- `valdist run --price X` runs at a price other than the spec's. Value
  percentiles are unchanged; `P(undervalued)` and the margins move.
- `valdist run --json` prints the versioned `to_json()` payload, so a run can be
  scripted. Refused with `--swings`, which the payload does not carry.

## 2026-10-21

### Added

- `valdist solve --price X` solves at today's price without editing the spec.

### Fixed

- `valdist solve --set` used to ignore misspelled or unknown names without
  saying so. Now it stops and tells you.

## 2026-09-26

### Added

- `clinical_v1` adapter for pre-revenue drug developers: net cash, less the discounted
  burn, plus a probability-weighted asset, with an explicit raise, a fractional
  `years_to_approval` and an optional `years_to_readout` that stops the burn at
  a failed readout. `equity_v2` discounts a negative cash flow forever. A
  negative `asset_value` draw is floored at zero and flagged
  (`clinical_asset_value_floored`): a `lognormal3` fit put 2.79% of one spec's
  asset draws below zero, silently subtracting value.
- `valdist run --swings`: each driver's own signed effect, p10 to p90, others at
  median. The tornado bar can borrow its sign from a shared factor (rate -0.093
  against a positive derivative on a clinical spec).
- `valdist solve`: the deterministic value at every driver's typed p50, and each
  driver's implied input at the price, with `--set NAME=VALUE` for branches.
  Implied inputs and branch values had been computed in ad-hoc scripts.

### Fixed

- Viewer: **All analyses** gains a currency column.

## 2026-09-20

### Changed

- Viewer: **All analyses** now fills in batches of 8 rather than in one blocking
  request.

## 2026-09-13

### Added

- Viewer: checkboxes in the analysis list, and **Run selected** on **All analyses**.

### Changed

- Viewer: opening **All analyses** shows cached results instead of running every
  spec; **Run all** runs the rest, and a run from an analysis page fills its row.

## 2026-09-10

### Added

- Viewer: multi-select filter on the **All analyses** table.
