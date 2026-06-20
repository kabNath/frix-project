"""Offline LLMStrategy behavior: with no ANTHROPIC_API_KEY it must fall back to TWAP
without raising (and without any network call)."""
from frix import ReplaySource, SimulatedVenue, ExecutionEngine, TWAP, LLMStrategy


def test_llm_falls_back_to_twap_without_api_key(make_step, friction, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    steps = [make_step(bid=99.95, ask=100.05, bid_size=100.0, ask_size=100.0, volume=1.0, ts=i)
             for i in range(12)]
    parent = 2.0

    # No key, no cache file -> every window falls back to TWAP-equivalent params.
    # If this raised, the test would error rather than fail an assertion.
    llm = LLMStrategy(cache_path="")
    llm_res = ExecutionEngine(ReplaySource(steps), SimulatedVenue(friction)).run(
        llm, "buy", parent, len(steps))

    twap_res = ExecutionEngine(ReplaySource(steps), SimulatedVenue(friction)).run(
        TWAP(), "buy", parent, len(steps))

    # TWAP-equivalent fallback reproduces TWAP exactly (market-only, same schedule).
    assert abs(llm_res.filled_qty - twap_res.filled_qty) < 1e-9
    assert abs(llm_res.is_bps - twap_res.is_bps) < 1e-9
    assert llm_res.maker_ratio == 0.0  # fallback crosses the spread; no passive fills
