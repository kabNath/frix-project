# Release dossier — FRIX v0.1.0

> Historical release dossier: records the planning state of v0.1.0, not current validation or publication instructions. Do not rerun the tag/publish commands below. See [README.md](README.md), [the technical guide](docs/TECHNICAL_GUIDE.md) and the repository's Releases page for the current state.

**Status: code and protocol ready; the published result tables are marked provisional.**

| | |
|---|---|
| Version | v0.1.0 |
| Branch | `main` |
| Commit | `24d9b5e` |
| License | MIT (`LICENSE`) |
| Tests | **41 passed** |

## 1. What is being released

A friction-realistic intraday execution benchmark whose contribution is a **null**
result: under honest friction, PPO, SAC and an LLM agent never beat a simple classical
schedule. This release adds the regression test the benchmark's own contribution was
missing, and fixes a selection bias in how the comparison baseline was chosen.

## 2. Code and tests

`frix/` (order book, friction model, venue, strategies, engine, `selection.py`),
`tests/` (engine, friction, LLM strategy, queue contention, selection protocol).

```bash
pip install -r requirements-dev.txt && pytest -q
```

## 3. Results shipped

`results.csv`, `figures/`. **Provisional** — not yet recomputed under the corrected protocol.

## 4. Documentation

`README.md`, including the honesty story and the new methodological-defect notice.

## 5. Demonstration

None yet. An interactive strategy/cost explorer is the next deliverable.

## 6. Installation

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt     # tests
```

## 7. Reproduction

```bash
python download.py      # Tardis free first-of-month tier, no API key
python run_phase0.py
python plots.py
```

## 8. Limitations, stated up front

- **The published IS tables are provisional.** The reference baseline was selected on
  the test set; `frix/selection.py` fixes the protocol but the tables have not been
  recomputed under it. The null is unlikely to reverse since the bias favours it.
- Single asset pair per run, one venue, no cross-venue routing.
- The LLM arm was evaluated on BTC only.

## 9. Publication procedure

```bash
git checkout main && pytest -q
git tag -a v0.1.0 -m "FRIX v0.1.0"
git push origin main --tags
gh release create v0.1.0 --title "FRIX v0.1.0" --notes-file RELEASE.md
```

**Requires explicit authorisation:** PyPI, public Hugging Face assets,
repository visibility changes, paid deployment.

## Release acceptance criteria — language

English is the default language of every public-facing and technical artifact
in this repository: source and comments, docstrings, README, technical
documentation, research reports, experimental protocols, benchmark reports,
tables, figures, notebooks, model cards, interfaces, Hugging Face assets,
commit messages, pull requests, changelogs, release notes, and installation
and deployment guides.

**Gate, run before tagging:**

```bash
python scripts/check_english.py --commits     # must print PASS
```

Audited 2026-12-15: **no French prose found** in any tracked file or in this
branch's commit messages. Git history is not rewritten to change its language.

## 10. Blockers

| item | blocks? |
|---|---|
| LOB data download (needs network + tardis-dev) | **yes** for the final tables |
| Push access | **yes, mechanically** |
