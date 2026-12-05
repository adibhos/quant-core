# Data pipeline

```
 Wikipedia / historical CSV ──► universe snapshots ──► membership intervals ─┐
                                                                            │
 Yahoo | IBKR ──► raw/<source>/SYM.parquet ──► cleaning ──► clean/daily/SYM.parquet
     (PriceSource)      (immutable, as sent)     (flags + QC)         │
                                                                      ▼
                                                PricePanel (dates × symbols)
                                                + point-in-time eligibility mask
```

| Layer | Contents | Rebuildable from |
|---|---|---|
| `raw/` | Vendor bars conformed to one schema. Never edited. | Vendor |
| `clean/` | Calendar-aligned bars, repairs, per-row flags, derived returns | `raw/` + `config/pipeline.yaml` |
| `reference/` | Universe snapshots and intervals, security master (sectors), QC and ingest reports | Snapshots + `raw/` |
| `_manifest.parquet` | Rows, date range, content hash and status per (layer, source, symbol) | n/a |

## Design decisions

**Source abstraction.** `PriceSource.fetch_daily(symbol, start, end)` is the only thing the pipeline
knows about a vendor. Yahoo is free and good for prototyping. IBKR (`--source ibkr`) is the same feed
the live bot trades on, which removes research-vs-live price mismatches. A paid survivorship-free
vendor (Norgate, CRSP via WRDS, Tiingo, Databento) plugs in as one more class.

**Survivorship bias.** Index membership is stored as dated snapshots and converted to `[start, end)`
intervals. The panel only lets a symbol be paired on dates it was actually in the index.
Import history with `quantcore universe import <csv> --index sp500`. The open-source
[fja05680/sp500](https://github.com/fja05680/sp500) "Historical Components & Changes" file works
as-is. Then run `quantcore universe snapshot` on a schedule to keep the history growing. Delisted names
have membership but no free price data. The ingest report counts them as `empty`, so the bias that
remains is measured.

**Adjustments.** `close` is split-adjusted (what traded), and `adj_close` is split- and
dividend-adjusted (total return). Spreads and correlations use `adj_close`. Position sizing and
transaction costs use `close`. Vendors re-adjust history whenever a dividend goes ex. Each incremental
update re-downloads a 14-day overlap and reloads the full history if the adjusted prices changed.

**Cleaning policy.** The cleaner flags first and fixes only what is unambiguous:

| Check | Action |
|---|---|
| Duplicate dates, bars on non-trading days | Dropped (counted) |
| Price ≤ 0 | Treated as missing |
| High/low not containing open/close | High/low widened (`flag_ohlc_repaired`) |
| Gap of 3 or fewer sessions | Forward-filled, volume 0 (`flag_filled`) |
| Longer gap | Left as NaN. Flat prices would fake low volatility |
| Spike that reverts next day, measured relative to the market | Replaced (`flag_bad_tick`) |
| Large persistent move relative to the market | Kept and flagged (`flag_large_move`). Real news, and a likely point where a pair breaks |
| Jump in adjusted price equal to a split ratio | Flagged (`flag_split_suspect`) and still a large move. If the vendor's split column confirms it, validation repairs it (R1) |
| Unchanged price on zero volume for 5+ sessions | `flag_stale` |

Outlier scales use trailing median/MAD windows, so no future data is involved. The market reference is
the cross-sectional median return of every stock in the store, which is robust to a bad print in any
single series.

**Point-in-time eligibility.** A symbol is tradable on day *t* only if, as of the close of *t-1*:
it was an index member, had one year of genuine history, traded at $10 or more, had a trailing
median dollar volume of at least $50M, and 95% of its recent prices were genuine observations.

## Every transformation, in order

Nothing else touches the data. Steps marked *flag* change no values.

| # | Where | Step | What it does |
|---|---|---|---|
| 1 | `schema.conform_raw` | Normalise | Dates to tz-naive session dates; columns renamed to one schema; all floats; missing `adj_close`/dividend/split filled with close/0/1. Duplicates kept. Written to `raw/` unchanged after this. |
| 2 | `pipeline.ingest` | Revision check | 14-session overlap re-downloaded; if adjusted prices moved > 0.01%, the full history is reloaded (vendor re-adjusted for a dividend or split). |
| 3 | `pipeline.market_proxy` | Market reference | Cross-sectional median daily log return of all stored names, compounded to an index. Used only by step 8. |
| 4 | `cleaning` 1 | Duplicates | Duplicate dates: keep the last row. |
| 5 | `cleaning` 1 | Off-calendar | Rows on non-NYSE sessions dropped. |
| 6 | `cleaning` 2 | Impossible values | Price ≤ 0 → missing; negative volume → missing; rows without close and adj close dropped. |
| 7 | `cleaning` 3 | OHLC repair | High set to max(O,H,L,C), low to min; missing open set to close (`flag_ohlc_repaired`). |
| 8 | `cleaning` 4 | Bad ticks | Market-relative log return with robust z > 10 (trailing 63-day median/MAD) **and** ≥ 10%, which reverses ≥ 70% the next day → prices set to missing, then filled in step 11 (`flag_bad_tick`). Uses one bar of hindsight; repairs vendor errors only. |
| 9 | `cleaning` 4 | Large moves | Same test, without waiting for the reversal (known at the close, so every extreme day including a bad tick) → kept unchanged (*flag*, `flag_large_move`). Before v0.4.1 only moves that did not revert the next day were flagged, one bar of hindsight. Feeds the signal block after news. |
| 10 | `cleaning` 5 | Split check | Jump matching a split ratio (2, 3, 1.5, ... ± 2%) → *flag*, and still a large move. A fall of 1/k on a day the vendor reports a k:1 split (stock's own move up to ±15%) = unadjusted split → repaired by validation (R1). |
| 11 | `cleaning` 6 | Calendar + gaps | Reindex to every session between first and last bar. Gaps ≤ 3 sessions: forward-fill close and adj close, OHLC = close, volume 0 (`flag_filled`). Longer gaps stay missing. |
| 12 | `cleaning` 7 | Stale | ≥ 5 sessions of unchanged price on zero volume → *flag* (`flag_stale`). |
| 13 | `cleaning` 8 | Derived | `adj_open/high/low` = OHLC × adj_close/close; `log_return` = Δ log adj_close; `dollar_volume` = close × volume. |
| 14 | `cleaning` 9 | QC report | Coverage below 97% is a *warning* only; exclusion is decided point-in-time (steps 16–17). |
| 14b | `pipeline.clean_symbol` | Validation ladder | Every rule re-checked on the output; repairs R1/R2 if needed; otherwise quarantine (see Validation below). |
| 15 | `panel.load_panel` | Wide panel | Skips quarantined symbols and symbols whose raw data is newer than their clean data. `genuine` = has a price and not filled, bad-tick or stale. `log_returns` only between two consecutive genuine prices; filled prices are kept in `adj_close` for marking to market but never reach the statistics. |
| 16 | `panel.compute_eligibility` | Eligibility | D-02 rules on data to *t−1*, AND index membership on *t*. |
| 17 | `formation` 1b | Coverage | Drop names with < 95% genuine prices, or any hole longer than 5 sessions, in the 252-session window. |
| 18 | `formation` 2 | Market removal | Residual returns rᵢ − βᵢ·r_SPY, β from the same window. Correlation distance needs ≥ 80% overlapping days. |
| 19 | `formation` 3–4 | Log prices | Cointegration, half-life and Hurst use log of *genuine* adj close; a pair needs ≥ 90% overlapping sessions. |

Deliberately **not** done: no interpolation, no winsorising or clipping of returns, no
standardisation, no filling of gaps longer than 3 sessions, no re-computing of dividend
adjustments unless validation finds the vendor's broken (R2), and no ticker-change mapping
(a renamed stock is two symbols; see Q-5).

## Missing data: when a stock is dropped

Fills never reach the statistics (step 15), so the remaining question is how much real data
must exist. Exclusion is decided **per date**, never for a symbol's whole history:

| Check | Window | Threshold | Effect |
|---|---|---|---|
| Eligibility (D-02) | trailing 63 sessions | ≥ 95% genuine | Not tradable that day |
| Formation coverage | 252-session window | ≥ 95% genuine | Not paired that month |
| Formation gap | 252-session window | no hole > 5 sessions | Not paired that month |

Why not drop a symbol permanently: deciding in 2015 that a stock is unusable because of a data
problem in 2020 uses future information. Example from the stored data: AMCR has a flat,
mostly zero-volume placeholder series from 2012 until its NYSE listing on 2019-06-11, then
clean data. The old whole-history rule (97% coverage) excluded it from every month; it is now
excluded only while its data is bad.

## Validation and repair ladder

After cleaning, `validation.py` re-checks the finished frame against every rule, independently
of the code that applied them (`pipeline.clean_symbol`):

```
clean ──► validate ──► ok ─────────────────────────────────────────► clean/ (status ok)
              │
              ├─ data problem with a verifiable fix ──► repair raw copy ──► clean ──► validate
              │                                                                   ├─► ok ──► clean/ (status repaired)
              │                                                                   └─► fail ─► quarantined
              └─ invariant broken (cleaner bug) or exception ──────────────────────────────► quarantined
```

| Rule | Kind | Checks |
|---|---|---|
| V01 index | invariant | Unique, sorted, on the NYSE calendar, no session missing between first and last bar |
| V02 schema | invariant | All columns present; floats are float64, flags are bool |
| V03 values | invariant | Prices > 0 and finite; volume ≥ 0 |
| V04 OHLC | invariant | High/low contain open/close, raw and adjusted |
| V05 gaps | invariant | Every remaining gap is longer than 3 sessions; close and adj close missing on the same rows |
| V06 fills | invariant | Filled rows repeat the previous price with zero volume; bad ticks lost their original price |
| V07 derived | invariant | `log_return`, `dollar_volume`, adjusted OHLC consistent with prices |
| V08 stale | invariant | Every 5+ session unchanged, zero-volume run is flagged |
| V09 split | data | No fall of 1/k on a day the vendor reports a k:1 split |
| V10 adjustment | data | adj_close/close ≤ 1 and changes only on dividend or split days |

| Repair | Fixes | Method | Verified |
|---|---|---|---|
| R1 split back-adjustment | V09 | Prices before the split ÷ k; volume × k; dividends ÷ k | Injected 4:1 split into real AAPL history: close restored exactly, adj close to 7×10⁻⁷ |
| R2 dividend-factor rebuild | V10 | adj close = close × ∏(1 − dividend ÷ previous close) over later ex-dates | Matches Yahoo's own adj close to ~1×10⁻⁶ on all 152 stored symbols |

**Why there is no "more aggressive" outlier pass.** A stricter spike rule (full-sample scale,
z > 8, two-day reversals) found 67 "unflagged spikes" in the stored data, nearly all real:
high-beta names on 2020-03-18 and 2025-04-09, for example APTV −30%. Deleting real crash days
would make the backtest look safer than reality. The second pass therefore only applies repairs
that are pinned down exactly by other vendor fields; anything else is quarantined, not guessed.

**Known blind spot.** A split the vendor neither applied nor recorded can't be verified from one
source. It shows up as a large move (which blocks new entries for that pair) and usually fails
cointegration. Catching it needs a second source (Q-9).

**Results on the stored data (Nov 2026, 152 symbols):** 152 ok, 0 repaired, 0 quarantined, no
false positives from any invariant. The invariant checks matter most when code changes, or on new
sources such as IBKR.

## Commands

```bash
pip install -e ".[dev]"            # add ",ibkr" for the IBKR source
quantcore universe snapshot           # today's S&P 500 + Nasdaq-100 constituents and sectors
quantcore universe import "S&P 500 Historical Components & Changes (Updated).csv" --index sp500
statarb run --limit 20              # smoke test: ingest + clean (+ validate) 20 symbols
statarb run                         # full universe (~650 symbols, ~10 min on Yahoo)
statarb report                      # QC summary
pytest
```

```python
from statarb.config import load_config
from statarb.data.store import DataStore
from statarb.data.panel import load_panel

cfg = load_config("config/pipeline.yaml")
store = DataStore(cfg.store_root)
panel = load_panel(store, store.list_symbols("clean"), cfg.filters,
                   intervals=store.read_reference("universe_intervals"), indices=cfg.indices)
panel.eligible_on("2020-06-01")     # pair candidates known on that morning
```
