"""
frix.llm_strategy — an LLM-augmented execution strategy.

Design: the LLM acts as a per-window META-CONTROLLER, not a per-step policy.
At the START of each window it is shown a compact, structured market summary and
asked for EXECUTION PARAMETERS (not actions). A deterministic executor then follows
those parameters for the whole window. One LLM call per window.

    LLM output (STRICT JSON only):
        {"participation_rate": 0.0-1.0, "passive_ratio": 0.0-1.0, "urgency": "low|med|high"}

    participation_rate  scales slice size vs a TWAP schedule (0.5 == TWAP pace).
    passive_ratio       splits each slice between posting a passive limit and crossing.
    urgency             mild multiplier on pace.

Reproducibility (critical):
    * temperature = 0 (claude-haiku-4-5-20251001 supports it).
    * On-disk response cache keyed by a hash of the EXACT prompt. On a cache hit no
      API call is made, so re-runs are deterministic and free.
    * The API key is read from ANTHROPIC_API_KEY (never hardcoded). `anthropic` is
      imported lazily so importing this module never requires the SDK to be installed.

On any parse / validation / API failure the executor falls back to TWAP-equivalent
parameters and logs a warning -- it never crashes the run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import deque

from .core import Order
from .strategies import ExecutionStrategy, StrategyContext

logger = logging.getLogger(__name__)

# Default: a small/fast current Claude model, for cost. Configurable via the ctor.
DEFAULT_MODEL = "claude-haiku-4-5-20251001"

# TWAP-equivalent parameters: participation_rate 0.5 -> pace 1.0, passive_ratio 0.0
# (all crossing), urgency "med" -> multiplier 1.0. The executor under these params
# reproduces a plain TWAP schedule exactly.
FALLBACK_PARAMS = {"participation_rate": 0.5, "passive_ratio": 0.0, "urgency": "med"}

_URGENCY_MULT = {"low": 0.75, "med": 1.0, "high": 1.5}

_SYSTEM_PROMPT = (
    "You are an order-execution meta-controller for optimal trade scheduling. "
    "Given a compact market summary for one execution window, choose parameters for a "
    "deterministic executor that will run for the whole window.\n"
    "Respond with STRICT JSON ONLY -- no prose, no markdown, no code fences -- with exactly "
    'these keys: {"participation_rate": <float 0..1>, "passive_ratio": <float 0..1>, '
    '"urgency": "low"|"med"|"high"}.\n'
    "Meaning of each parameter:\n"
    "- participation_rate scales trade pace vs a TWAP schedule (0.5 = TWAP pace; higher "
    "front-loads, lower defers and risks a costly market-out at the deadline).\n"
    "- passive_ratio is the fraction of each slice posted as passive limit orders at the "
    "touch instead of crossing the spread (higher earns the maker side but risks "
    "non-execution and adverse selection).\n"
    "- urgency mildly tunes overall aggressiveness.\n"
    "Guidance: wider spread or higher realized volatility generally favors more passive "
    "posting; a large remaining quantity with few steps left favors higher participation "
    "and urgency."
)


class LLMStrategy(ExecutionStrategy):
    """LLM-as-meta-controller execution strategy.

    Plugs into ExecutionEngine like any other ExecutionStrategy -- no protocol changes.
    """

    name = "LLM"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        cache_path: str = "llm_cache.json",
        vol_window: int = 20,
        max_tokens: int = 128,
    ):
        self.model = model
        self.cache_path = cache_path
        self.vol_window = vol_window
        self.max_tokens = max_tokens
        self.temperature = 0.0  # fixed for reproducibility

        self._mids: deque[float] = deque(maxlen=vol_window)
        self._params: dict = dict(FALLBACK_PARAMS)
        self._cache: dict[str, str] = self._load_cache()
        self._client = None  # lazily constructed on first cache miss

    # ------------------------------------------------------------------ ABC
    def decide(self, ctx: StrategyContext) -> list[Order]:
        # Re-decide window parameters once, at the start of each window.
        if ctx.step == 0:
            self._params = self._get_params(ctx)

        orders = self._build_orders(ctx, self._params)

        # Maintain a trailing (look-ahead-free) mid buffer for the realized-vol signal
        # used at the next window start. Updated AFTER the summary is built.
        mid = ctx.book.mid()
        if mid:
            self._mids.append(mid)
        return orders

    # -------------------------------------------------------- deterministic exec
    def _build_orders(self, ctx: StrategyContext, params: dict) -> list[Order]:
        slices_left = max(1, ctx.n_steps - ctx.step)
        twap_slice = ctx.remaining / slices_left

        pace = 2.0 * params["participation_rate"]          # 0.5 -> 1.0 (TWAP)
        pace *= _URGENCY_MULT[params["urgency"]]
        target = min(ctx.remaining, twap_slice * pace)
        if target <= 1e-9:
            return []

        passive_qty = target * params["passive_ratio"]
        cross_qty = target - passive_qty

        orders: list[Order] = []
        if cross_qty > 1e-9:
            orders.append(Order(ctx.side, cross_qty, "market"))
        if passive_qty > 1e-9:
            px = ctx.book.best_bid() if ctx.side == "buy" else ctx.book.best_ask()
            if px is None:                                  # no touch -> cross instead
                orders.append(Order(ctx.side, passive_qty, "market"))
            else:
                orders.append(Order(ctx.side, passive_qty, "limit", price=px))
        return orders

    # ------------------------------------------------------------- meta-control
    def _get_params(self, ctx: StrategyContext) -> dict:
        prompt = self._user_prompt(ctx)
        key = self._cache_key(prompt)

        text = self._cache.get(key)
        if text is None:
            try:
                text = self._call_api(prompt)
            except Exception as e:  # noqa: BLE001 -- never crash the run on API issues
                logger.warning("LLM API call failed (%s); using TWAP-equivalent fallback", e)
                return dict(FALLBACK_PARAMS)
            self._cache[key] = text
            self._save_cache()
        return self._parse_params(text)

    def _market_summary(self, ctx: StrategyContext) -> dict:
        mid = ctx.book.mid() or 0.0
        spread = ctx.book.spread() or 0.0
        spread_bps = (spread / mid * 1e4) if mid else 0.0
        # Values are rounded so trivial float noise can't fragment the cache.
        return {
            "side": ctx.side,
            "spread_bps": round(spread_bps, 2),
            "top_imbalance": round(ctx.book.imbalance(levels=1), 3),
            "realized_vol_bps": round(self._realized_vol_bps(), 3),
            "remaining_qty": round(ctx.remaining, 4),
            "steps_remaining": int(ctx.n_steps - ctx.step),
        }

    def _user_prompt(self, ctx: StrategyContext) -> str:
        return json.dumps(self._market_summary(ctx), sort_keys=True, separators=(",", ":"))

    def _realized_vol_bps(self) -> float:
        mids = list(self._mids)
        if len(mids) < 2:
            return 0.0
        rets = [mids[i] / mids[i - 1] - 1.0 for i in range(1, len(mids)) if mids[i - 1]]
        if len(rets) < 2:
            return 0.0
        m = sum(rets) / len(rets)
        var = sum((r - m) ** 2 for r in rets) / (len(rets) - 1)
        return (var ** 0.5) * 1e4

    # ----------------------------------------------------------------- parsing
    def _parse_params(self, text: str) -> dict:
        try:
            raw = self._extract_json(text)
            p = min(1.0, max(0.0, float(raw["participation_rate"])))
            q = min(1.0, max(0.0, float(raw["passive_ratio"])))
            u = str(raw.get("urgency", "med")).lower()
            if u not in _URGENCY_MULT:
                u = "med"
            return {"participation_rate": p, "passive_ratio": q, "urgency": u}
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "LLM response parse/validation failed (%s); using TWAP-equivalent fallback. "
                "Raw=%r", e, (text or "")[:200],
            )
            return dict(FALLBACK_PARAMS)

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = (text or "").strip()
        try:
            return json.loads(text)
        except Exception:  # noqa: BLE001 -- tolerate stray prose/fences around the object
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                raise ValueError("no JSON object found in response")
            return json.loads(text[start:end + 1])

    # ----------------------------------------------------------------- the API
    def _call_api(self, user_prompt: str) -> str:
        if self._client is None:
            import anthropic  # lazy: importing this module never requires the SDK
            self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return next((b.text for b in resp.content if b.type == "text"), "")

    # ----------------------------------------------------------------- caching
    def _cache_key(self, user_prompt: str) -> str:
        canonical = "|".join(
            [self.model, str(self.temperature), str(self.max_tokens), _SYSTEM_PROMPT, user_prompt]
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, str]:
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not read LLM cache %s (%s); starting empty", self.cache_path, e)
        return {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            parent = os.path.dirname(self.cache_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, indent=0, sort_keys=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not write LLM cache %s (%s)", self.cache_path, e)
