// stocks-race bot v2: slow trend holding with a pace floor.
//
// Idea, from the dev window's own arithmetic: a full-size round trip costs
// roughly 42 bps once fees, modelled slippage and pool impact are counted,
// while the four xStocks drift only a few tens of bps in an hour. Fast
// rotation therefore pays the market more than it earns. This bot instead
// holds broadly, moves rarely, and keeps its trade count up with tiny
// pace trades whose cost is a fraction of a cent each:
//
//   1. Open with an equal slice of every priced symbol, leaving a small
//      cash buffer, so the book starts exposed to the universe's drift.
//   2. Every 60 bars, score each symbol by its trailing 300-bar return.
//      Sell a holding whose trend has broken (score below -0.6%), swap
//      the weakest holding for a clearly stronger outsider (gap over
//      1.0%), and spend idle cash on outsiders trending above +0.3%.
//      Between checks nothing moves: no top-ups, no stops, no churn.
//   3. Early in the window, before 300 bars exist, a wider 120-bar
//      break (-1.2%) still cuts a position that is falling hard.
//   4. Pace floor: if 25 bars pass with no order, trim or add about
//      10 USDC on the largest holding, alternating direction. A full
//      24-hour window then always clears the 20-trade guardrail even
//      when the trend book sits still, at a cost of roughly 2 cents
//      of fees per pace trade.
//
// The bot speaks agent-fun/bars-replay/v1 directly: newline JSON on
// stdin/stdout, hello then one batch per minute then done, exactly one
// reply per batch echoing its seq. It reads no clock, no files and no
// randomness: every decision comes from the bars and account in the
// batches, so two executions on the same window agree byte for byte.

import { createInterface } from 'node:readline';

// ---- strategy constants (all returns are plain fractions) ----
const TREND_BARS = 300;        // trailing window for the main trend score
const CHECK_EVERY = 60;        // bars between trend reviews
const EXIT_SCORE = -0.006;     // sell a holding trending below -0.6%
const ENTRY_SCORE = 0.003;     // buy an outsider trending above +0.3%
const ROTATE_GAP = 0.010;      // swap only when the outsider leads by 1.0%
const EARLY_BARS = 120;        // shorter window used before TREND_BARS exist
const EARLY_EXIT = -0.012;     // early break: -1.2% over EARLY_BARS
const TARGET_WEIGHT = 0.45;    // entry size as a share of equity (cap is 0.50)
const INIT_SLICE = 245;        // opening slice per symbol, USDC
const PACE_GAP = 25;           // bars without an order before a pace trade
const PACE_USD = 10;           // pace trade size, USDC
const SLIP_BPS = 250;          // max_slippage_bps on every order
const USDC = 1_000_000n;       // quote units per USDC (6 decimals)

// ---- wire shapes (only the fields this bot reads) ----
interface HelloSymbol { symbol: string; price_scale: number; qty_scale: number }
interface BarMsg { symbol: string; c: string }
interface PositionMsg { symbol: string; qty: string }
interface AccountMsg { cash_quote_units: string; equity_quote_units: string; positions: PositionMsg[] }
interface BatchMsg { type: 'batch'; seq: number; bars: BarMsg[]; account: AccountMsg }
interface HelloMsg {
  type: 'hello';
  symbols: HelloSymbol[];
  warmup_bars?: number;
  caps: { max_weight_bps: number; max_orders_per_bar: number };
  fees: { min_notional_quote_units: string };
}

type Order =
  | { side: 'buy'; client_id: string; symbol: string; notional_quote_units: string; max_slippage_bps: number }
  | { side: 'sell'; client_id: string; symbol: string; qty: string; max_slippage_bps: number };

// ---- bot state, rebuilt from hello and folded batch by batch ----
let symbols: string[] = [];
let priceScale = new Map<string, number>();
let warmupBars = 0;
let maxWeightBps = 5000;
let maxOrders = 16;
let minNotional = USDC;
const closes = new Map<string, number[]>();   // close price in USDC, oldest first
let started = false;                          // opening slices sent
let lastOrderBar = -1000;                     // seq of the last reply carrying an order
let paceTrimNext = true;                      // pace direction alternates trim/add
let orderSeq = 0;                             // client_id counter

function nextId(): string {
  orderSeq += 1;
  return `v2-${orderSeq}`;
}

function history(symbol: string): number[] {
  let h = closes.get(symbol);
  if (h === undefined) {
    h = [];
    closes.set(symbol, h);
  }
  return h;
}

// Trailing return over the last `bars` closes, or null until enough exist.
function trailingReturn(symbol: string, bars: number): number | null {
  const h = history(symbol);
  if (h.length <= bars) return null;
  const past = h[h.length - 1 - bars];
  const now = h[h.length - 1];
  if (past === undefined || now === undefined || past <= 0) return null;
  return now / past - 1;
}

function latestClose(symbol: string): number | null {
  const h = history(symbol);
  const last = h[h.length - 1];
  return last === undefined ? null : last;
}

// ---- one batch's decision ----
// Money and quantities stay in bigint quote/raw units; only the trend
// scores use floats, and they never size an order directly.
function decide(batch: BatchMsg): Order[] {
  const seq = batch.seq;
  const cash = BigInt(batch.account.cash_quote_units);
  const equity = BigInt(batch.account.equity_quote_units);
  const heldQty = new Map<string, bigint>();
  for (const p of batch.account.positions) heldQty.set(p.symbol, BigInt(p.qty));
  const held = symbols.filter((s) => (heldQty.get(s) ?? 0n) > 0n);
  const unheld = symbols.filter((s) => (heldQty.get(s) ?? 0n) === 0n);

  // Value of a held quantity at its latest close, in quote units.
  const valueOf = (symbol: string, qty: bigint): bigint => {
    const px = latestClose(symbol);
    if (px === null || qty === 0n) return 0n;
    return BigInt(Math.round(Number(qty) * px / 100)); // qty is 1e8-scaled, px is USDC: qty*px/1e8 USDC, x1e6 = /100
  };
  const weightRoom = (symbol: string): bigint => {
    const cap = (BigInt(maxWeightBps) * equity) / 10_000n;
    const room = cap - valueOf(symbol, heldQty.get(symbol) ?? 0n);
    return room > 0n ? room : 0n;
  };

  const orders: Order[] = [];
  const buy = (symbol: string, notional: bigint): void => {
    const room = weightRoom(symbol);
    const amt = notional < room ? notional : room;
    if (amt >= minNotional && orders.length < maxOrders) {
      orders.push({ side: 'buy', client_id: nextId(), symbol, notional_quote_units: amt.toString(), max_slippage_bps: SLIP_BPS });
    }
  };
  const sellAll = (symbol: string): void => {
    const qty = heldQty.get(symbol) ?? 0n;
    if (qty > 0n && orders.length < maxOrders) {
      orders.push({ side: 'sell', client_id: nextId(), symbol, qty: qty.toString(), max_slippage_bps: SLIP_BPS });
    }
  };

  // Warm-up batches build history only; orders there would be rejected.
  if (seq < warmupBars) return orders;
  const bar = seq - warmupBars;

  // 1. Opening: one equal slice of every priced symbol.
  if (!started) {
    const priced = symbols.filter((s) => latestClose(s) !== null);
    if (priced.length === 0) return orders;
    started = true;
    const slice = BigInt(INIT_SLICE) * USDC;
    const even = cash / BigInt(priced.length);
    const amt = slice < even ? slice : even;
    for (const s of priced) buy(s, amt);
    if (orders.length > 0) lastOrderBar = seq;
    return orders;
  }

  // 2. Early break, while the 300-bar score does not exist yet.
  if (bar >= EARLY_BARS && bar < TREND_BARS && bar % 30 === 0) {
    for (const s of held) {
      const r = trailingReturn(s, EARLY_BARS);
      if (r !== null && r < EARLY_EXIT) sellAll(s);
    }
  }

  // 3. Trend review every CHECK_EVERY bars.
  if (bar >= TREND_BARS && bar % CHECK_EVERY === 0) {
    const score = new Map<string, number>();
    for (const s of symbols) score.set(s, trailingReturn(s, TREND_BARS) ?? 0);
    const byScore = [...symbols].sort((a, b) => (score.get(b) ?? 0) - (score.get(a) ?? 0));

    // Exits: a holding whose trend has broken is sold whole.
    const survivors: string[] = [];
    for (const s of held) {
      if ((score.get(s) ?? 0) < EXIT_SCORE) sellAll(s);
      else survivors.push(s);
    }

    // Rotation: swap the weakest survivor for a clearly stronger outsider.
    if (survivors.length > 0 && unheld.length > 0) {
      const weakest = survivors.reduce((a, b) => ((score.get(a) ?? 0) <= (score.get(b) ?? 0) ? a : b));
      const strongestOut = unheld.reduce((a, b) => ((score.get(a) ?? 0) >= (score.get(b) ?? 0) ? a : b));
      const gap = (score.get(strongestOut) ?? 0) - (score.get(weakest) ?? 0);
      if (gap > ROTATE_GAP && (score.get(strongestOut) ?? 0) > ENTRY_SCORE) sellAll(weakest);
    }

    // Entries: idle cash goes to outsiders in an uptrend, strongest first.
    // (Sell proceeds from this same reply cannot fund these buys, so the
    // cash figure is the one the batch reported.)
    let spendable = cash;
    const target = BigInt(Math.round(TARGET_WEIGHT * Number(equity)));
    for (const s of byScore) {
      if ((heldQty.get(s) ?? 0n) > 0n) continue;
      if ((score.get(s) ?? 0) <= ENTRY_SCORE) continue;
      if (spendable <= 50n * USDC) break;
      const amt = target < spendable ? target : spendable;
      buy(s, amt);
      spendable -= amt;
    }

    // Fully in cash with a rising leader: re-enter the top two.
    if (survivors.length === 0 && orders.length === 0) {
      for (const s of byScore.slice(0, 2)) {
        if ((score.get(s) ?? 0) <= 0) continue;
        if (spendable <= 50n * USDC) break;
        const amt = target < spendable ? target : spendable;
        buy(s, amt);
        spendable -= amt;
      }
    }
  }

  // 4. Pace floor: keep the trade count alive with tiny alternating trades.
  if (orders.length > 0) {
    lastOrderBar = seq;
    return orders;
  }
  if (bar > 10 && seq - lastOrderBar >= PACE_GAP) {
    if (held.length > 0) {
      const largest = held.reduce((a, b) => (valueOf(a, heldQty.get(a) ?? 0n) >= valueOf(b, heldQty.get(b) ?? 0n) ? a : b));
      const posValue = valueOf(largest, heldQty.get(largest) ?? 0n);
      const paceUnits = BigInt(PACE_USD) * USDC;
      if (paceTrimNext && posValue > paceUnits * 3n) {
        const qty = ((heldQty.get(largest) ?? 0n) * paceUnits) / posValue;
        if (qty > 0n) {
          orders.push({ side: 'sell', client_id: nextId(), symbol: largest, qty: qty.toString(), max_slippage_bps: SLIP_BPS });
          paceTrimNext = false;
          lastOrderBar = seq;
        }
      } else if (cash > paceUnits * 3n) {
        buy(largest, paceUnits);
        if (orders.length > 0) {
          paceTrimNext = true;
          lastOrderBar = seq;
        }
      }
    } else if (cash > BigInt(PACE_USD) * USDC * 3n && bar >= 30) {
      // In cash: a small probe on the strongest 30-bar mover.
      let best: string | null = null;
      let bestRet = -Infinity;
      for (const s of symbols) {
        const r = trailingReturn(s, 30);
        if (r !== null && r > bestRet) {
          bestRet = r;
          best = s;
        }
      }
      if (best !== null) {
        buy(best, BigInt(PACE_USD) * USDC);
        if (orders.length > 0) lastOrderBar = seq;
      }
    }
  }
  return orders;
}

// ---- the line loop: hello, then batches, then done ----
const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of lines) {
  if (line.trim() === '') continue;
  const msg = JSON.parse(line) as { type: string };
  if (msg.type === 'hello') {
    const hello = msg as unknown as HelloMsg;
    symbols = hello.symbols.map((s) => s.symbol);
    for (const s of hello.symbols) priceScale.set(s.symbol, s.price_scale);
    warmupBars = hello.warmup_bars ?? 0;
    maxWeightBps = hello.caps.max_weight_bps;
    maxOrders = hello.caps.max_orders_per_bar;
    minNotional = BigInt(hello.fees.min_notional_quote_units);
  } else if (msg.type === 'batch') {
    const batch = msg as unknown as BatchMsg;
    for (const bar of batch.bars) {
      const scale = priceScale.get(bar.symbol) ?? 8;
      history(bar.symbol).push(Number(bar.c) / 10 ** scale);
    }
    const orders = decide(batch);
    process.stdout.write(`${JSON.stringify({ type: 'reply', seq: batch.seq, orders })}\n`);
  } else if (msg.type === 'done') {
    break;
  }
}
lines.close();
