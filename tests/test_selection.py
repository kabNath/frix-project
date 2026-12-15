"""The reference baseline must not be chosen on the data used to test against it,
and the split must respect that these windows are a time series.
"""
import random

import pytest

from frix.selection import (LITERATURE_DEFAULT, autocorrelation_report,
                            interleaved_bias_report, select_reference,
                            selection_bias_report, split_windows)


def _iid_series(mean, n, spread, seed):
    rng = random.Random(seed)
    return [mean + rng.uniform(-spread, spread) for _ in range(n)]


def _ar1_series(mean, n, spread, seed, rho=0.85):
    """Windows that carry a regime, as consecutive LOB windows do."""
    rng = random.Random(seed)
    x, out = 0.0, []
    for _ in range(n):
        x = rho * x + rng.gauss(0, spread)
        out.append(mean + x)
    return out


@pytest.fixture
def baselines():
    # three baselines with the SAME true mean: any apparent winner is noise
    return {
        "Almgren-Chriss": _iid_series(5.0, 80, 1.0, 1),
        "TWAP": _iid_series(5.0, 80, 1.0, 2),
        "Submit-and-leave": _iid_series(5.0, 80, 1.0, 3),
    }


@pytest.fixture
def ar1_baselines():
    return {
        "Almgren-Chriss": _ar1_series(5.0, 80, 0.5, 11),
        "TWAP": _ar1_series(5.0, 80, 0.5, 12),
        "Submit-and-leave": _ar1_series(5.0, 80, 0.5, 13),
    }


# ---------------------------------------------------------------- splitting

def test_chronological_split_is_ordered_disjoint_and_embargoed():
    sel, inf, emb = split_windows(80, embargo=3)
    assert max(sel) < min(emb) < max(emb) < min(inf), "halves must be in time order"
    assert set(sel).isdisjoint(inf) and set(emb).isdisjoint(set(sel) | set(inf))
    assert len(emb) == 3
    assert sorted(set(sel) | set(emb) | set(inf)) == list(range(80))


def test_embargo_separates_the_halves_in_time():
    sel, inf, _ = split_windows(80, embargo=5)
    assert min(inf) - max(sel) == 6, "there must be a real gap, not an adjacency"


def test_zero_embargo_is_allowed_but_leaves_the_halves_adjacent():
    sel, inf, emb = split_windows(80, embargo=0)
    assert emb == ()
    assert min(inf) - max(sel) == 1


def test_chronological_split_is_deterministic():
    assert split_windows(87) == split_windows(87), "a re-rollable split is not pre-registrable"


def test_too_large_an_embargo_is_rejected():
    with pytest.raises(ValueError):
        split_windows(10, selection_frac=0.5, embargo=20)


def test_interleaved_mode_still_available_but_separate():
    sel, inf, emb = split_windows(80, mode="interleaved")
    assert emb == ()
    assert max(sel) > 40, "interleaved places selection windows throughout the series"


def test_unknown_split_mode_is_rejected():
    with pytest.raises(ValueError):
        split_windows(80, mode="random")


# ------------------------------------------------- temporal dependence

def test_autocorrelation_detects_dependence_and_sizes_the_embargo():
    rep = autocorrelation_report(_ar1_series(5.0, 200, 0.5, 7, rho=0.85), max_lag=12)
    assert rep["acf"][1] > 0.4, f"AR(1) rho=0.85 should show strong lag-1, got {rep['acf'][1]:.3f}"
    # 0.85^k stays above the 2/sqrt(200)=0.141 band out to about lag 12
    assert rep["suggested_embargo"] >= 5, (
        f"strong AR(1) should demand a multi-window embargo, got "
        f"{rep['suggested_embargo']}")


def test_autocorrelation_rarely_demands_an_embargo_for_independent_windows():
    """Over replications, not on one draw: the band is a 5% threshold."""
    demanded = 0
    for s in range(100):
        rep = autocorrelation_report(_iid_series(5.0, 200, 1.0, 900 + s), max_lag=12)
        if rep["suggested_embargo"] > 0:
            demanded += 1
    assert demanded < 20, (
        f"iid windows demanded an embargo in {demanded}/100 draws; the "
        f"contiguous-run rule should keep this near the 5% band rate")


def test_interleaved_split_leaks_on_dependent_windows(ar1_baselines):
    """The reason the default is chronological, demonstrated over replications.

    With autocorrelated windows, an interleaved split puts each selection
    window beside an inference window, so the two halves are near-duplicates
    and the split stops protecting against the winner's curse: its choice
    agrees with simply peeking at everything far more often than a
    chronological split's does.
    """
    inter_agree = chrono_agree = 0
    reps = 200
    for r in range(reps):
        b = {name: _ar1_series(5.0, 60, 0.5, seed=900 * r + j, rho=0.85)
             for j, name in enumerate(("Almgren-Chriss", "TWAP", "Submit-and-leave"))}
        rep = interleaved_bias_report(b)
        inter_agree += rep["interleaved_agrees_with_peek"]
        chrono_agree += rep["chronological_agrees_with_peek"]
    assert inter_agree > chrono_agree, (
        f"interleaved agreed with peek {inter_agree}/{reps}, chronological "
        f"{chrono_agree}/{reps} — expected interleaving to leak more"
    )


# ------------------------------------------------------------- protocols

def test_fixed_protocol_ignores_the_data(baselines):
    choice = select_reference(baselines, protocol="fixed")
    assert choice.name == LITERATURE_DEFAULT and choice.protocol == "fixed"
    assert len(choice.inference_windows) == 80, "fixed protocol keeps every window"
    shuffled = {k: sorted(v) for k, v in baselines.items()}
    assert select_reference(shuffled, protocol="fixed").name == LITERATURE_DEFAULT


def test_fixed_protocol_rejects_an_unknown_name(baselines):
    with pytest.raises(KeyError):
        select_reference(baselines, protocol="fixed", fixed_name="NotABaseline")


def test_split_protocol_tests_on_windows_it_did_not_select_on(baselines):
    choice = select_reference(baselines, protocol="split", embargo=3)
    sel, inf, emb = split_windows(80, embargo=3)
    assert set(choice.inference_windows) == set(inf)
    assert set(choice.inference_windows).isdisjoint(sel)
    assert set(choice.inference_windows).isdisjoint(emb)
    assert choice.split_mode == "chronological"


def test_split_protocol_defaults_to_chronological(baselines):
    assert select_reference(baselines, protocol="split").split_mode == "chronological"


def test_interleaved_split_is_labelled_when_requested(baselines):
    choice = select_reference(baselines, protocol="split", split_mode="interleaved")
    assert "INTERLEAVED" in choice.note


def test_peek_protocol_is_labelled_as_biased(baselines):
    choice = select_reference(baselines, protocol="peek")
    assert "biased" in choice.note.lower()
    assert len(choice.inference_windows) == 80


def test_peek_picks_the_luckiest_of_equal_baselines(baselines):
    """With identical true means, peeking still produces a 'winner' — that is the bug."""
    peek = select_reference(baselines, protocol="peek")
    means = {k: sum(v) / len(v) for k, v in baselines.items()}
    assert means[peek.name] == min(means.values())
    assert means[peek.name] < sum(means.values()) / len(means)


def test_unknown_protocol_is_rejected(baselines):
    with pytest.raises(ValueError):
        select_reference(baselines, protocol="whatever")


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        select_reference({})
    with pytest.raises(ValueError):
        select_reference({"a": []})


def test_reference_choice_is_printable(baselines):
    s = str(select_reference(baselines, protocol="split"))
    assert "reference=" in s and "protocol=split" in s and "split=chronological" in s


# --------------------------------------------------------- bias reporting

def test_bias_report_has_the_right_shape(baselines):
    rep = selection_bias_report(baselines, embargo=2)
    assert rep["n_selection"] + rep["n_inference"] + rep["n_embargoed"] == 80
    assert rep["split_mode"] == "chronological"
    assert rep["chosen_on_selection_half"] in baselines
    assert rep["optimism_bps"] == pytest.approx(
        rep["mean_on_selection_half"] - rep["mean_on_inference_half"])


def test_winners_curse_is_negative_in_expectation():
    """The point of the split protocol, demonstrated rather than asserted.

    On ONE dataset the chosen baseline can happen to look good on both halves —
    the winner's curse is an expectation over datasets, not a guarantee on a
    draw. So replicate: many datasets in which every baseline has the SAME true
    mean, and check the baseline selected on the earlier windows is, on average,
    worse on the later ones than it looked on the ones that chose it.
    """
    optimisms = []
    for rep_i in range(300):
        b = {name: _iid_series(5.0, 40, 1.0, seed=1000 * rep_i + j)
             for j, name in enumerate(("Almgren-Chriss", "TWAP", "Submit-and-leave"))}
        optimisms.append(selection_bias_report(b, embargo=0)["optimism_bps"])
    mean_optimism = sum(optimisms) / len(optimisms)
    assert mean_optimism < 0, (
        f"expected the selection half to flatter the chosen baseline on average, "
        f"got {mean_optimism:+.4f} bps over {len(optimisms)} replications")
    assert abs(mean_optimism) > 0.05, (
        f"optimism {mean_optimism:+.4f} bps is implausibly small; check the split")
