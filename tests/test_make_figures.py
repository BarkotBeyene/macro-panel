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
