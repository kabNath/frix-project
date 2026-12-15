// FRIX execution simulator, ported to JavaScript.
//
// A faithful port of frix.core + frix.engine for the taker and passive paths
// the four baseline strategies exercise. It is held to the Python engine by a
// deterministic order book and reference results shipped alongside
// (frix_reference.json), and the page reports the comparison rather than
// asserting equivalence.
//
// The cost decomposition is the part worth getting exactly right. An earlier
// version of the Python engine folded the adverse-selection cost into each
// fill's fee: the shortfall was correct, because is_bps summed both, but the
// published `fees` column was wrong for maker-heavy strategies. Here fee and
// adverse_cost are separate on every fill, and the page checks that
// fees_bps + adverse_bps + price_bps reconstitutes is_bps.

'use strict';

(function (global) {

  // ------------------------------------------------------------ order book ---
  class OrderBook {
    constructor(bids, asks, ts) {
      this.bids = bids.slice();   // [[price, size], ...] descending
      this.asks = asks.slice();   // ascending
      this.ts = ts;
    }
    bestBid() { return this.bids.length ? this.bids[0][0] : null; }
    bestAsk() { return this.asks.length ? this.asks[0][0] : null; }
    mid() {
      const b = this.bestBid(), a = this.bestAsk();
      return (b !== null && a !== null) ? (b + a) / 2 : null;
    }
    sizeAt(side, price) {
      const levels = side === 'buy' ? this.bids : this.asks;
      for (const [p, s] of levels) if (Math.abs(p - price) < 1e-9) return s;
      return 0;
    }
    /** Walk the book for `qty`; returns {avg, filled}. */
    walk(side, qty) {
      const levels = side === 'buy' ? this.asks : this.bids;
      let need = qty, notional = 0, filled = 0;
      for (const [p, s] of levels) {
        if (need <= 1e-12) break;
        const take = Math.min(need, s);
        notional += take * p; filled += take; need -= take;
      }
      return {avg: filled > 0 ? notional / filled : 0, filled};
    }
  }

  // --------------------------------------------------------------- venue ---
  class SimulatedVenue {
    constructor(friction) {
      this.f = friction;
      this.books = []; this.futureMids = [];
      this.resting = []; this.stepIdx = -1; this.lastVolume = 0; this.book = null;
    }
    prepare(steps) {
      this.books = steps.map(s => s.book);
      this.futureMids = steps.map(s => s.book.mid());
      this.stepIdx = -1;
    }
    onStep(step) {
      this.stepIdx += 1; this.book = step.book; this.lastVolume = step.volume;
    }
    execIdx() {
      let i = this.stepIdx + Math.max(0, this.f.latency_steps);
      if (this.books.length) i = Math.min(i, this.books.length - 1);
      return i;
    }
    execBook() { return this.books[this.execIdx()] || this.book; }

    submit(order) {
      if (order.qty <= 0) return [];
      if (order.type === 'market') {
        // The marketable order lands at t+latency, not now.
        const book = this.execBook();
        const {avg, filled} = book.walk(order.side, order.qty);
        if (filled <= 0) return [];
        const fee = filled * avg * this.f.taker_fee_bps / 1e4;
        return [{side: order.side, qty: filled, price: avg, fee,
                 liquidity: 'taker', ts: book.ts, adverse_cost: 0}];
      }
      const applyIdx = this.execIdx();
      const b = this.books[applyIdx] || this.book;
      const qa = b.sizeAt(order.side, order.price);
      this.resting.push({order, remaining: order.qty, queue_ahead: qa, apply_idx: applyIdx});
      return [];
    }

    collectRestingFills(maxFill) {
      const fills = [], still = [];
      let avail = this.lastVolume, totalReturned = 0;
      for (const r of this.resting) {
        if (r.apply_idx > this.stepIdx) { still.push(r); continue; }
        const o = r.order;
        const bb = this.book.bestBid(), ba = this.book.bestAsk();
        const eligible = (o.side === 'buy' && bb !== null && o.price >= bb) ||
                         (o.side === 'sell' && ba !== null && o.price <= ba);
        if (eligible && avail > 0) {
          const eat = Math.min(r.queue_ahead, avail);
          r.queue_ahead -= eat; avail -= eat;
          if (r.queue_ahead <= 1e-12 && avail > 0) {
            const intended = Math.min(r.remaining, avail);
            const allowed = (maxFill !== undefined && maxFill !== null)
              ? Math.min(intended, Math.max(0, maxFill - totalReturned)) : intended;
            r.remaining -= intended;
            const notAllowed = intended - allowed;
            if (notAllowed > 0) { r.remaining += notAllowed; avail += notAllowed; }
            if (allowed > 0) {
              avail -= allowed; totalReturned += allowed;
              const fee = allowed * o.price * this.f.maker_fee_bps / 1e4;
              const fi = Math.min(this.stepIdx + this.f.adverse_selection_horizon_steps,
                                  this.futureMids.length - 1);
              let futureMid = this.futureMids.length ? this.futureMids[fi] : null;
              if (futureMid === null || futureMid === undefined) futureMid = this.book.mid() || o.price;
              const adverseUnit = o.side === 'buy'
                ? Math.max(0, o.price - futureMid) : Math.max(0, futureMid - o.price);
              fills.push({side: o.side, qty: allowed, price: o.price, fee,
                          liquidity: 'maker', ts: this.book.ts,
                          adverse_cost: adverseUnit * allowed});
            }
          }
        }
        if (r.remaining > 1e-12) still.push(r);
      }
      this.resting = still;
      return fills;
    }
    cancelAll() {
      const u = this.resting.reduce((s, r) => s + r.remaining, 0);
      this.resting = []; return u;
    }
  }

  // ---------------------------------------------------------- strategies ---
  const Strategies = {
    TWAP: () => ({
      name: 'TWAP',
      decide: (c) => [{side: c.side, qty: c.remaining / Math.max(1, c.n_steps - c.step), type: 'market'}],
    }),
    POV: (rho) => ({
      name: 'POV',
      decide: (c) => {
        const target = rho * c.recent_volume;
        const floor = c.remaining / Math.max(1, c.n_steps - c.step);
        return [{side: c.side, qty: Math.min(c.remaining, Math.max(target, floor)), type: 'market'}];
      },
    }),
    SubmitAndLeave: () => ({
      name: 'SubmitAndLeave',
      decide: (c) => {
        if (c.step > 0 || c.resting_size > 0) return [];
        const px = c.side === 'buy' ? c.book.bestBid() : c.book.bestAsk();
        if (px === null) return [];
        return [{side: c.side, qty: c.remaining, type: 'limit', price: px}];
      },
    }),
    AlmgrenChriss: (sigma, eta, lam) => ({
      name: 'Almgren-Chriss',
      _frac: null,
      decide(c) {
        if (!this._frac) {
          const k = Math.sqrt(lam * sigma * sigma / Math.max(eta, 1e-12));
          const n = c.n_steps;
          this._frac = (k * n < 1e-6)
            ? Array.from({length: n + 1}, (_, j) => 1 - j / n)
            : Array.from({length: n + 1}, (_, j) =>
                Math.sinh(k * (n - j)) / Math.sinh(k * n));
        }
        const f = this._frac;
        const target = c.parent_qty * (f[c.step] - f[Math.min(c.step + 1, f.length - 1)]);
        return [{side: c.side, qty: Math.min(c.remaining, Math.max(0, target)), type: 'market'}];
      },
    }),
  };

  // -------------------------------------------------------------- engine ---
  function run(steps, friction, strategy, side, parentQty, horizonSteps) {
    const used = steps.slice(0, horizonSteps);
    const arrivalMid = used[0].book.mid();
    const venue = new SimulatedVenue(friction);
    venue.prepare(used);

    const fills = [];
    let remaining = parentQty;
    const recent = [];
    const n = used.length;

    for (let i = 0; i < n; i++) {
      const step = used[i];
      venue.onStep(step);

      for (const f of venue.collectRestingFills(remaining)) {
        const fqty = Math.min(f.qty, remaining);
        if (fqty <= 0) { venue.cancelAll(); break; }
        const per = Math.max(1e-9, f.qty);
        fills.push({...f, qty: fqty,
                    fee: f.fee / per * fqty,
                    adverse_cost: f.adverse_cost / per * fqty});
        remaining -= fqty;
      }
      if (remaining <= 1e-9) continue;

      const restingSize = venue.resting.reduce((s, r) => s + r.remaining, 0);
      const ctx = {
        step: i, n_steps: n, side, remaining, parent_qty: parentQty,
        book: step.book, arrival_mid: arrivalMid, resting_size: restingSize,
        recent_volume: recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length
                                     : step.volume,
      };
      for (const o of strategy.decide(ctx)) {
        if (!o || o.qty <= 1e-12) continue;
        const capped = {...o, qty: Math.min(o.qty, remaining)};
        for (const f of venue.submit(capped)) {
          const fqty = Math.min(f.qty, remaining);
          if (fqty <= 0) continue;
          const per = Math.max(1e-9, f.qty);
          fills.push({...f, qty: fqty,
                      fee: f.fee / per * fqty,
                      adverse_cost: f.adverse_cost / per * fqty});
          remaining -= fqty;
        }
      }
      recent.push(step.volume);
      if (recent.length > 10) recent.shift();
    }

    const res = result(fills, side, parentQty, arrivalMid);
    res.fills = fills;
    res.nSteps = n;
    // inventory remaining after each step, for the execution schedule
    const inv = new Float64Array(n + 1);
    inv[0] = parentQty;
    let fi = 0, held = parentQty;
    for (let i = 0; i < n; i++) {
      while (fi < fills.length && fills[fi].ts <= used[i].book.ts) { held -= fills[fi].qty; fi++; }
      inv[i + 1] = held;
    }
    res.inventory = inv;
    return res;
  }

  /** The cost formulas, matching frix.engine.ExecutionResult exactly. */
  function result(fills, side, parentQty, arrivalMid) {
    const filled = fills.reduce((s, f) => s + f.qty, 0);
    const notional = fills.reduce((s, f) => s + f.qty * f.price, 0);
    const feesPaid = fills.reduce((s, f) => s + f.fee, 0);
    const advPaid = fills.reduce((s, f) => s + (f.adverse_cost || 0), 0);
    const avgPrice = filled > 0 ? notional / filled : 0;
    const sign = side === 'buy' ? 1 : -1;

    if (filled <= 0) {
      return {is_bps: NaN, fees_bps: 0, adverse_bps: 0, price_bps: NaN,
              maker_ratio: 0, completion: 0, filled_qty: 0, avg_price: 0, arrival_mid: arrivalMid};
    }
    const priceCost = sign * (avgPrice - arrivalMid);
    const perUnit = priceCost + (feesPaid + advPaid) / filled;
    const arrNotional = filled * arrivalMid;
    return {
      is_bps: perUnit / arrivalMid * 1e4,
      fees_bps: feesPaid / arrNotional * 1e4,
      adverse_bps: advPaid / arrNotional * 1e4,
      price_bps: sign * (avgPrice - arrivalMid) / arrivalMid * 1e4,
      maker_ratio: fills.length ? fills.filter(f => f.liquidity === 'maker').length / fills.length : 0,
      completion: Math.max(0, Math.min(1, filled / parentQty)),
      filled_qty: filled, avg_price: avgPrice, arrival_mid: arrivalMid,
      n_fills: fills.length,
    };
  }

  function booksFromJson(bookData) {
    return bookData.map(b => ({
      ts: b.ts, volume: b.volume,
      book: new OrderBook(b.bids, b.asks, b.ts),
    }));
  }

  global.FRIX = {OrderBook, SimulatedVenue, Strategies, run, result, booksFromJson};

})(window);
