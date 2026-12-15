"""The reference baseline must not be chosen on the data used to test against it."""
import random

import pytest

from frix.selection import (LITERATURE_DEFAULT, ReferenceChoice, select_reference,
                            selection_bias_report, split_windows)


def _series(mean, n, spread, seed):
    rng = random.Random(seed)
    return [mean + rng.uniform(-spread, spread) for _ in range(n)]


@pytest.fixture
def baselines():
    # three baselines with the SAME true mean: any apparent winner is noise
    return {
        "Almgren-Chriss": _series(5.0, 80, 1.0, 1),
        "TWAP": _series(5.0, 80, 1.0, 2),
        "Submit-and-leave": _series(5.0, 80, 1.0, 3),
    }


def test_split_is_disjoint_and_covers_everything():
    sel, inf = split_windows(80)
    assert set(sel).isdisjoint(inf)
    assert sorted(set(sel) | set(inf)) == list(range(80))
    assert len(sel) > 0 and len(inf) > 0


def test_split_is_deterministic():
    assert split_windows(87) == split_windows(87), "a re-rollable split is not pre-registrable"


def test_split_is_interleaved_not_a_front_back_cut():
    sel, _ = split_windows(80)
    # a front/back cut would put every selection index below 40
    assert max(sel) > 40, "split must interleave so regime effects do not land in one half"


def test_fixed_protocol_ignores_the_data(baselines):
    choice = select_reference(baselines, protocol="fixed")
    assert choice.name == LITERATURE_DEFAULT
    assert choice.protocol == "fixed"
    assert len(choice.inference_windows) == 80, "fixed protocol keeps every window"
    # shuffling the numbers must not change the choice
    shuffled = {k: sorted(v) for k, v in baselines.items()}
    assert select_reference(shuffled, protocol="fixed").name == LITERATURE_DEFAULT


def test_fixed_protocol_rejects_an_unknown_name(baselines):
    with pytest.raises(KeyError):
        select_reference(baselines, protocol="fixed", fixed_name="NotABaseline")


def test_split_protocol_tests_on_windows_it_did_not_select_on(baselines):
    choice = select_reference(baselines, protocol="split")
    sel, inf = split_windows(80)
    assert set(choice.inference_windows) == set(inf)
    assert set(choice.inference_windows).isdisjoint(sel), (
        "the inference half must not contain a window used to choose the reference"
    )


def test_peek_protocol_is_labelled_as_biased(baselines):
    choice = select_reference(baselines, protocol="peek")
    assert "biased" in choice.note.lower()
    assert len(choice.inference_windows) == 80


def test_peek_picks_the_luckiest_of_equal_baselines(baselines):
    """With identical true means, peeking still produces a 'winner' -- that is the bug."""
    peek = select_reference(baselines, protocol="peek")
    means = {k: sum(v) / len(v) for k, v in baselines.items()}
    assert means[peek.name] == min(means.values())
    # and that winner's mean is below the average of all three: the winner's curse
    assert means[peek.name] < sum(means.values()) / len(means)


def test_bias_report_has_the_right_shape(baselines):
    rep = selection_bias_report(baselines)
    assert rep["n_selection"] + rep["n_inference"] == 80
    assert isinstance(rep["same_choice"], bool)
    assert rep["chosen_on_selection_half"] in baselines
    assert rep["chosen_by_peeking_at_everything"] in baselines
    assert rep["optimism_bps"] == pytest.approx(
        rep["mean_on_selection_half"] - rep["mean_on_inference_half"])


def test_winners_curse_is_negative_in_expectation():
    """The point of the split protocol, demonstrated rather than asserted.

    On ONE dataset the chosen baseline can happen to look good on both halves --
    the winner's curse is an expectation over datasets, not a guarantee on a
    draw. So replicate: generate many datasets in which every baseline has the
    SAME true mean, and check that the baseline selected on one half is, on
    average, worse on the untouched half than it looked on the half that chose it.
    """
    optimisms = []
    for rep_i in range(300):
        b = {name: _series(5.0, 40, 1.0, seed=1000 * rep_i + j)
             for j, name in enumerate(("Almgren-Chriss", "TWAP", "Submit-and-leave"))}
        optimisms.append(selection_bias_report(b)["optimism_bps"])
    mean_optimism = sum(optimisms) / len(optimisms)
    assert mean_optimism < 0, (
        f"expected the selection half to flatter the chosen baseline on average, "
        f"got {mean_optimism:+.4f} bps over {len(optimisms)} replications"
    )
    # and it should be a material fraction of the effect sizes FRIX reports (~1 bps)
    assert abs(mean_optimism) > 0.05, (
        f"optimism {mean_optimism:+.4f} bps is implausibly small; check the split"
    )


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
    assert "reference=" in s and "protocol=split" in s
