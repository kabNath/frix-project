# The reported fee was not a fee

Found 2026-12-15, while building `app.py`. The interface displayed a 13.01 bps
fee for a strategy running against a 1.00 bps maker fee. That is not a rounding
problem, so it was traced.

## What was wrong

`SimulatedVenue.collect_resting_fills` in `frix/core.py` computed each passive
fill's adverse-selection cost and then **added it into that fill's `fee`
field**:

```python
fee += adverse_cost * fqty
fills.append(Fill(o.side, fqty, o.price, fee, "maker", self.book.ts))
```

`Fill.fee` therefore carried fee + adverse selection, and every consumer that
read it as a fee read the sum. `ExecutionResult.fees_paid` and `fees_bps` are
both such consumers.

## What was *not* wrong

Implementation shortfall. `is_bps` added `fees_paid / filled_qty` to the price
cost, so it counted both components — which is correct, because adverse
selection is a cost the trader actually bears. The headline result of this
repository is a shortfall comparison, and no shortfall figure changes.

Reproduced on the synthetic book, seed 1, `Submit-and-leave`, buy 40 units over
60 steps, taker 5 bps / maker 1 bps / adverse horizon 5 steps:

| Quantity | Before the split | After the split |
|---|---:|---:|
| `is_bps` | 5.545203 | **5.545203** |
| `fees_bps` | 6.045078 | **0.99995** |
| `adverse_bps` | not reported | **5.045** |
| `price_bps` | not reported | **-0.4999** |

`0.99995` rather than `1.00000` because the fee is charged on the fill price
while bps are quoted against the arrival mid; the two differ by half a spread.

## Who was affected

Only strategies that rest passively, in proportion to how much they rest. A
taker-only strategy has zero adverse-selection cost, so its fee column was
always a fee.

The published table in `README.md` reports a `fees` column alongside maker
share:

| Method | fees (as published) | maker % |
|---|---:|---:|
| TWAP, VWAP, POV, Almgren–Chriss | 5.00–5.00 | 0.0 |
| Submit-and-leave | 5.01 | 1.1 |
| LLM (Claude meta-controller) | 5.04 | 5.1 |
| PPO (5 seeds) | 4.15 | 82.1 |

The taker-only rows are unaffected. The **PPO row is affected**: at 82.1 %
maker fills, a fee of 0.82 × 1 + 0.18 × 5 ≈ 1.72 bps is what the fee schedule
implies, against 4.15 bps published — the difference is adverse selection that
was reported as fee. Submit-and-leave and the LLM arm are affected to the
extent of their small maker shares.

**The IS column of that table stands.** Only the fee column, for the maker-heavy
rows, was a conflated number. Re-deriving the corrected split for the real-data
rows requires re-running the evaluation on the real captures, which needs the
data download and is not done here; the README now flags the column rather than
silently restating it.

## The fix

`Fill` gains `adverse_cost`, kept separate, plus a `total_cost` property.
`ExecutionResult` gains `adverse_paid`, `adverse_bps` and `price_bps`.
`is_bps` adds fees and adverse selection explicitly, which leaves it
numerically identical. The engine's partial-fill path rescales both components,
not the fee alone — rescaling only the fee would have charged the whole
adverse-selection cost on a fraction of the quantity.

## A test that was pinning the bug

`tests/test_friction.py::test_passive_fill_before_adverse_mid_move_is_penalized`
asserted `adverse.fee > flat.fee`. That assertion passed **because** of the
conflation: it pinned the field rather than the economics, so the bug had a test
defending it. It now asserts `adverse.total_cost > flat.total_cost`, that the
exchange fee does *not* depend on where the mid goes next, and that
`adverse_cost` is zero on a flat future and positive on an adverse one.

This is the second time in this repository that a test turned out to encode the
thing it should have caught — the first was the single-draw winner's-curse
assertion in `tests/test_selection.py`. A test written from the code's current
behaviour inherits the code's mistakes.

## Regression cover

`tests/test_fee_adverse_split.py`, 14 cases:

- a fully passive fill is charged the maker fee and nothing else;
- a taker fill is charged the taker fee and has zero adverse cost;
- `price_bps + fees_bps + adverse_bps` reconstructs `is_bps` to 1e-9 across
  5 seeds × 2 strategies, for completed orders;
- the pre-fix shortfall 5.545203 comes out of the fixed code;
- a capped partial fill rescales the adverse cost along with the fee.

Suite: 55 passed.
