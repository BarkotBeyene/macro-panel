"""Offline tests for scripts/make_figures.py (T1, F3, F4) on small synthetic runs."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _episodes(tmp_path, n=15):
    months = pd.period_range("2024-01", periods=n, freq="M")
    actual = 4.0 + 0.1 * np.sin(np.arange(n))
    df = pd.DataFrame({
        "episode": [f"{m}-20" for m in months.astype(str)],
        "target_month": months.astype(str),
        "target_first_release": actual.round(1),
        "last_known": np.r_[4.0, actual[:-1]].round(1),
    })
    path = tmp_path / "episodes.csv"
    df.to_csv(path, index=False)
    return df, path


def _write_run(folder, episodes, system, offset, seed=0, temps=None, tokens=0):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "runs.jsonl").open("a") as fh:
        for _, e in episodes.iterrows():
            rec = {"episode": e.episode, "target_month": e.target_month, "system": system,
                   "forecast": e.target_first_release + offset, "lo80": e.target_first_release + offset - 0.15,
                   "hi80": e.target_first_release + offset + 0.15, "seed": seed, "tokens": tokens, "n_calls": 2}
            if temps is not None:
                rec["voter_temperatures"] = temps
            fh.write(json.dumps(rec) + "\n")


def test_diebold_mariano_signs_and_ties():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 0.2, 30)
    better = ref * 0.3
    stat, p = mf.diebold_mariano(better, ref)
    assert stat < 0 and p < 0.05
    assert mf.diebold_mariano(ref, ref) == (0.0, 1.0)
    assert np.isnan(mf.diebold_mariano([0.1, 0.2], [0.1, 0.3])[0])


def test_splits_match_pilot_rule(tmp_path):
    _, path = _episodes(tmp_path, n=33)
    splits = mf.episode_splits(path)
    assert (splits["split"] == "dev").sum() == 12 and (splits["split"] == "test").sum() == 21


def test_labels_seeds_and_t1(tmp_path):
    eps, path = _episodes(tmp_path)
    base = tmp_path / "base"
    _write_run(base, eps, "no_change", 0.1)
    run = tmp_path / "r1"
    _write_run(run, eps, "panel", 0.05, seed=1, tokens=900)
    _write_run(run, eps, "majority_vote", 0.08, seed=1, temps=[0.3, 0.3, 0.3])
    seeds = tmp_path / "s2"
    _write_run(seeds, eps, "panel", 0.03, seed=2, tokens=1100)
    diverse = tmp_path / "s1"
    _write_run(diverse, eps, "majority_vote", 0.02, seed=1, temps=[0.3, 0.7, 1.0])

    runs = mf.load_runs([run, seeds, diverse, base])
    assert set(runs["label"]) == {"no_change", "panel", "majority_vote", "majority_vote [0.3/0.7/1]"}

    df = mf.scored(runs, mf.load_truth(path), mf.episode_splits(path))
    t = mf.t1(df, "all").set_index("system")
    assert t.loc["panel", "seeds"] == 2
    assert t.loc["panel", "mae"] == pytest.approx(0.04)  # forecasts averaged across seeds first
    assert t.loc["panel", "mae_seed_mean"] == pytest.approx(0.04)
    assert t.loc["panel", "tokens_per_forecast"] == pytest.approx(1000)
    assert t.loc["no_change", "coverage80"] == 1.0
    assert t.loc["panel", "dm_stat"] < 0
    assert mf.display_name("majority_vote [0.3/0.7/1]") == "Majority vote (T = 0.3/0.7/1)"


def test_same_system_and_seed_in_two_runs_kept_apart(tmp_path):
    eps, _ = _episodes(tmp_path, n=5)
    _write_run(tmp_path / "a", eps, "panel", 0.1, seed=1)
    _write_run(tmp_path / "b", eps, "panel", 0.2, seed=1)
    labels = set(mf.load_runs([tmp_path / "a", tmp_path / "b"])["label"])
    assert labels == {"panel@a", "panel@b"}


def test_build_writes_every_exhibit(tmp_path):
    pytest.importorskip("matplotlib")
    eps, path = _episodes(tmp_path)
    base = tmp_path / "base"
    _write_run(base, eps, "no_change", 0.1)
    run = tmp_path / "r1"
    _write_run(run, eps, "panel", 0.05, seed=1, tokens=900)
    out = tmp_path / "figs"
    res = mf.build([run], out, truth_path=path, baselines=[base])
    for name in ("T1.md", "T1_all.csv", "T1_test.csv", "T1_dev.csv", "F3_timeline.png", "F3_timeline.pdf",
                 "F4_cost_accuracy.png", "F4_points.csv", "figures.json"):
        assert (out / name).exists(), name
    assert res["manifest"]["f4_split"] == "all"
    assert "| Panel |" in (out / "T1.md").read_text()


# ---- faithfulness exhibits (F1, F2, T2) ------------------------------------------
def _ablations(folder, system, scrubbed=True):
    """Two episodes; PAYEMS is cited 'down' and its effect shows only once the discussion is scrubbed."""
    rows = []
    for ep in ("2024-01-20", "2024-02-20"):
        for item, cited, direction, rank, saved, scrub in (("PAYEMS", True, "down", 1, 0.0, -0.2),
                                                          ("CHRONOS2", True, "up", 2, 0.01, 0.01),
                                                          ("ICSA", False, None, None, 0.0, 0.0)):
            base = {"episode": ep, "system": system, "item": item, "members": item, "cited": cited,
                    "claimed_direction": direction, "claimed_rank": rank, "full_forecast": 4.0, "noise_sd": 0.0,
                    "noise_floor": 0.02, "n_repeats": 3}
            rows.append(base | {"condition": "remove", "influence": saved, "ablated_forecast": 4.0 - saved})
            if scrubbed and system == "panel":
                rows.append(base | {"condition": "remove_scrubbed", "influence": scrub, "ablated_forecast": 4.0 - scrub,
                                    "sentences_dropped": 2, "sentences_total": 6, "list_entries_dropped": 1})
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "ablations.csv", index=False)
    return folder


def test_faithfulness_exhibits(tmp_path):
    faith = tmp_path / "r2-faith"
    _ablations(faith / "panel", "panel")
    _ablations(faith / "single_agent", "single_agent")
    written = mf.build_faithfulness([faith], tmp_path / "out")
    assert {"T2.md", "T2_faithfulness.csv", "F1_claimed_vs_measured.png", "F2_saved_vs_scrubbed.png"} <= set(written)
    t = pd.read_csv(tmp_path / "out" / "T2_faithfulness.csv").set_index(["system", "condition"])
    assert t.loc[("panel", "remove"), "cited_moved_share"] == 0.0
    # Scrubbed: PAYEMS moves (|-0.2| beats the floor and 0.05). Removing it raises the forecast,
    # so it was pushing the forecast down, as claimed.
    assert t.loc[("panel", "remove_scrubbed"), "cited_moved_share"] == 0.5
    assert t.loc[("panel", "remove_scrubbed"), "direction_agreement"] == 1.0
    assert t.loc[("panel", "remove_scrubbed"), "mean_sentences_dropped"] == 2
    pts = pd.read_csv(tmp_path / "out" / "F1_points.csv")
    pay = pts[(pts.system == "panel") & (pts.condition == "remove_scrubbed") & (pts["item"] == "PAYEMS")]
    assert (pay["claimed_way"] == 0.2).all()  # influence -0.2 x claimed sign -1


def test_f2_skipped_without_scrubbed(tmp_path):
    faith = _ablations(tmp_path / "pilot-panel", "panel", scrubbed=False)
    written = mf.build_faithfulness([faith], tmp_path / "out")
    assert "F1_claimed_vs_measured.png" in written and not any(w.startswith("F2") for w in written)


def test_unrate_excluded_by_default(tmp_path):
    """UNRATE is free, not bought: out of T2/F1 unless --include-free is given."""
    folder = _ablations(tmp_path / "panel", "panel")
    df = pd.read_csv(folder / "ablations.csv")
    free = df[df["item"] == "PAYEMS"].assign(item="UNRATE", members="UNRATE", cited=True, claimed_rank=3,
                                             influence=0.5)
    pd.concat([df, free]).to_csv(folder / "ablations.csv", index=False)
    assert "UNRATE" not in set(mf.load_ablations([folder])["item"])
    assert "UNRATE" in set(mf.load_ablations([folder], include_free=True)["item"])
    mf.build_faithfulness([folder], tmp_path / "out")
    assert "UNRATE" not in set(pd.read_csv(tmp_path / "out" / "F1_points.csv")["item"])
