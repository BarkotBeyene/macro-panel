"""Paper exhibits for accuracy, intervals and cost: T1, F3 and F4.

Reads one or more agent run folders (results/final/<run_id>/ or results/forecasts/<run_id>/)
plus the baseline runs, scores every system against first-release UNRATE, and writes:

    <out>/
        T1.md               T1 for every split, formatted for the paper
        T1_all.csv          all scored episodes (33 in the final run)
        T1_test.csv         the 21 test episodes (not used to develop the prompts)
        T1_dev.csv          the 12 development (pilot) episodes
        F3_timeline.png/.pdf    first release, no-change and panel with 80% bands
        F4_cost_accuracy.png/.pdf   tokens per forecast against MAE, one point per system
        F4_points.csv       the numbers behind F4
        figures.json        inputs (with sha256), splits and settings, for provenance

T1 columns: MAE, RMSE, Diebold-Mariano test vs no-change (absolute-error loss, with the
Harvey-Leybourne-Newbold small-sample correction, two-sided p), 80% coverage, mean
interval width, Winkler score (the 80% interval score; lower is better), tokens, LLM calls
and evidence credits per forecast.

Seeds: if a system has more than one seed (stretch run S2), its point and interval
forecasts are averaged across seeds per episode before scoring, and T1 adds the mean and
SD of MAE and coverage computed seed by seed.

Labels: majority-vote records whose voters did not all run at 0.3 are labelled with their
temperatures, e.g. "majority_vote [0.3/0.7/1.0]" (stretch run S1). Any other system that
appears with the same seed in two run folders is labelled "system@run_id".

The faithfulness exhibits (F1, F2, T2) are added to EXHIBITS by their owner.

Usage:
    python scripts/make_figures.py results/final/r1-main
    python scripts/make_figures.py results/final/r1-main results/final/s1-mv-diverse --out results/final/figures
    python scripts/make_figures.py results/forecasts/20261124-211538-agents     # the pilot
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.build_episodes import EPISODES_PATH  # noqa: E402
from src.evaluation.forecasting import interval_score, load_truth  # noqa: E402
from src.evaluation.runlog import read_runs  # noqa: E402

BASELINE_RUNS = sorted((REPO_ROOT / "results" / "forecasts").glob("*-baselines"))
REFERENCE = "no_change"
PILOT_SIZE = 12  # same rule as src.agents.orchestrator.select_episodes(["pilot"])
DEFAULT_MV_TEMPS = (0.3, 0.3, 0.3)

ORDER = ["no_change", "ar1", "chronos2", "timesfm3", "single_agent", "majority_vote", "panel"]
NAMES = {
    "no_change": "No change", "ar1": "AR(1)", "chronos2": "Chronos-2", "timesfm3": "TimesFM-3",
    "single_agent": "Single agent", "majority_vote": "Majority vote", "panel": "Panel",
}
BASELINES = {"no_change", "ar1", "chronos2", "timesfm3"}

# Colors (validated reference palette, light mode): text inks for truth and labels,
# gray for no-change and the baselines, slot-1 blue for the panel and the LLM systems.
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
GRAY = "#8c8c8c"
GRAY_BAND = "#dcdcdc"
BLUE = "#257de0"
BLUE_BAND = "#cfe1f7"


# ---- loading ----------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_files(path: Path) -> list[Path]:
    path = Path(path)
    return sorted(path.rglob("runs.jsonl")) if path.is_dir() else [path]


def _temps(v) -> tuple | None:
    if isinstance(v, (list, tuple)) and len(v):
        return tuple(round(float(t), 2) for t in v)
    return None


def load_runs(paths) -> pd.DataFrame:
    """Read each run folder on its own, then label systems so runs can be combined."""
    frames = []
    for p in paths:
        for f in _run_files(p):
            df = read_runs(f)
            df["run_id"] = f.parent.name
            if "seed" not in df.columns:
                df["seed"] = 0
            df["seed"] = pd.to_numeric(df["seed"], errors="coerce").fillna(0).astype(int)
            df["label"] = df["system"]
            if "voter_temperatures" in df.columns:
                is_mv = df["system"] == "majority_vote"
                temps = df.loc[is_mv, "voter_temperatures"].map(_temps)
                diverse = temps.notna() & (temps != DEFAULT_MV_TEMPS)
                df.loc[temps[diverse].index, "label"] = temps[diverse].map(
                    lambda t: "majority_vote [" + "/".join(f"{x:g}" for x in t) + "]")
            frames.append(df)
    if not frames:
        raise SystemExit("no runs.jsonl found in the given paths")
    runs = pd.concat(frames, ignore_index=True)
    # Same label and seed in two run folders: keep both, told apart by run id.
    clash = runs.groupby(["label", "seed"])["run_id"].transform("nunique") > 1
    runs.loc[clash, "label"] = runs.loc[clash, "label"] + "@" + runs.loc[clash, "run_id"]
    return runs


def episode_splits(truth_path: Path) -> pd.DataFrame:
    """target_month -> split ("dev" = the 12 pilot episodes, "test" = the rest)."""
    ep = pd.read_csv(truth_path)
    ep = ep.sort_values("episode").reset_index(drop=True)
    idx = np.unique(np.round(np.linspace(0, len(ep) - 1, PILOT_SIZE)).astype(int))
    ep["split"] = "test"
    ep.loc[idx, "split"] = "dev"
    ep["target_month"] = pd.to_datetime(ep["target_month"]).dt.to_period("M").dt.to_timestamp()
    return ep[["target_month", "split"]]


def scored(runs: pd.DataFrame, truth: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    df = runs.merge(truth, on="target_month", how="left").merge(splits, on="target_month", how="left")
    return df.dropna(subset=["actual", "forecast"])


def seed_mean(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (label, target_month): forecasts averaged across seeds."""
    agg = df.groupby(["label", "target_month"]).agg(
        forecast=("forecast", "mean"), lo80=("lo80", "mean"), hi80=("hi80", "mean"),
        actual=("actual", "first"), split=("split", "first"),
        tokens=("tokens", "mean"), n_calls=("n_calls", "mean"), credits=("credits", "mean"),
        n_seeds=("seed", "nunique"),
    )
    return agg.reset_index()


# ---- statistics -------------------------------------------------------------------

def diebold_mariano(e_sys, e_ref) -> tuple[float, float]:
    """DM test on absolute-error loss, h = 1, HLN-corrected, two-sided p from t(n-1).

    Returns (statistic, p). Negative statistic = the system has lower loss than the reference.
    """
    d = np.abs(np.asarray(e_sys, float)) - np.abs(np.asarray(e_ref, float))
    n = len(d)
    if n < 3:
        return np.nan, np.nan
    var = np.mean((d - d.mean()) ** 2)
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (np.sign(d.mean()) * np.inf, 0.0)
    dm = d.mean() / np.sqrt(var / n)
    dm *= np.sqrt((n - 1) / n)  # HLN correction for h = 1
    p = 2 * stats.t.sf(abs(dm), df=n - 1)
    return float(dm), float(p)


def _coverage(g: pd.DataFrame) -> float:
    iv = g.dropna(subset=["lo80", "hi80"])
    return ((iv["actual"] >= iv["lo80"]) & (iv["actual"] <= iv["hi80"])).mean() if len(iv) else np.nan


def t1(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """T1 for one split ("all", "test" or "dev")."""
    part = df if split == "all" else df[df["split"] == split]
    if part.empty:
        return pd.DataFrame()
    mean = seed_mean(part)
    ref = mean[mean["label"] == REFERENCE].set_index("target_month")
    n_split = part["target_month"].nunique()
    rows = []
    for label, g in mean.groupby("label"):
        g = g.set_index("target_month")
        err = g["forecast"] - g["actual"]
        iv = g.dropna(subset=["lo80", "hi80"])
        row = {
            "system": label,
            "episodes": len(g),
            "of": n_split,
            "seeds": int(g["n_seeds"].max()),
            "mae": err.abs().mean(),
            "rmse": np.sqrt((err**2).mean()),
            "bias": err.mean(),
            "dm_stat": np.nan,
            "dm_p": np.nan,
            "coverage80": _coverage(g),
            "width80": (iv["hi80"] - iv["lo80"]).mean() if len(iv) else np.nan,
            "winkler80": interval_score(iv["actual"], iv["lo80"], iv["hi80"]).mean() if len(iv) else np.nan,
            "tokens_per_forecast": g["tokens"].mean(),
            "calls_per_forecast": g["n_calls"].mean(),
            "credits_per_forecast": g["credits"].mean(),
        }
        if label != REFERENCE and not ref.empty:
            shared = g.index.intersection(ref.index)
            row["dm_stat"], row["dm_p"] = diebold_mariano(
                g.loc[shared, "forecast"] - g.loc[shared, "actual"],
                ref.loc[shared, "forecast"] - ref.loc[shared, "actual"],
            )
        if row["seeds"] > 1:
            per_seed = part[part["label"] == label].groupby("seed")
            maes = per_seed.apply(lambda s: (s["forecast"] - s["actual"]).abs().mean())
            covs = per_seed.apply(_coverage)
            row.update(mae_seed_mean=maes.mean(), mae_seed_sd=maes.std(ddof=1),
                       coverage_seed_mean=covs.mean(), coverage_seed_sd=covs.std(ddof=1))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_o"] = out["system"].map(_order_key)
    return out.sort_values(["_o", "system"]).drop(columns="_o").reset_index(drop=True)


def _order_key(label: str) -> int:
    base = label.split("@")[0].split(" [")[0]
    return ORDER.index(base) if base in ORDER else len(ORDER)


def display_name(label: str) -> str:
    base, _, run = label.partition("@")
    name, _, temps = base.partition(" [")
    out = NAMES.get(name, name)
    if temps:
        out += f" (T = {temps.rstrip(']')})"
    if run:
        out += f" ({run})"
    return out


# ---- formatting -------------------------------------------------------------------

def t1_markdown(table: pd.DataFrame, title: str) -> str:
    if table.empty:
        return f"### {title}\n\nNo forecasts in this split.\n"
    seeds = (table["seeds"] > 1).any()
    head = ["System", "n", "MAE", "RMSE", "DM vs no-change (p)", "80% coverage", "Width",
            "Winkler", "Tokens", "Calls", "Credits"]
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table.iterrows():
        n = f"{r.episodes}" + ("" if r.episodes == r["of"] else f" of {r['of']}")
        if r.seeds > 1:
            n += f" × {r.seeds} seeds"
        mae = f"{r.mae:.3f}"
        if seeds and r.seeds > 1:
            mae += f" ({r.mae_seed_mean:.3f} ± {r.mae_seed_sd:.3f})"
        dm = "—" if pd.isna(r.dm_p) else f"{r.dm_stat:+.2f} ({r.dm_p:.2f})"
        cov = "—" if pd.isna(r.coverage80) else f"{r.coverage80:.0%}"
        f = lambda v, d=3: "—" if pd.isna(v) else f"{v:.{d}f}"  # noqa: E731
        lines.append("| " + " | ".join([
            display_name(r.system), n, mae, f(r.rmse), dm, cov, f(r.width80), f(r.winkler80),
            f"{r.tokens_per_forecast:,.0f}", f(r.calls_per_forecast, 1), f(r.credits_per_forecast, 1),
        ]) + " |")
    lines += ["", "MAE and RMSE in percentage points. DM: Diebold–Mariano statistic on absolute errors vs "
              "no-change (negative = lower error than no-change), HLN-corrected, two-sided p. Winkler: "
              "80% interval score (lower is better). Tokens, calls and credits are per forecast.", ""]
    if seeds:
        lines.insert(-1, "With several seeds, forecasts are averaged across seeds before scoring; "
                         "the bracket gives the mean ± SD of MAE computed seed by seed.")
    return "\n".join(lines)


# ---- figures ----------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK_2,
        "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 200,
    })
    return plt


def _save(fig, out: Path, stem: str) -> list[str]:
    files = []
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight")
        files.append(f"{stem}.{ext}")
    return files


def f3_timeline(df: pd.DataFrame, truth: pd.DataFrame, splits: pd.DataFrame, out: Path,
                system: str = "panel") -> list[str]:
    """First release, no-change and one LLM system over every episode, with 80% bands."""
    plt = _plt()
    mean = seed_mean(df)
    t = truth.merge(splits, on="target_month").sort_values("target_month")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))

    months = pd.date_range(t["target_month"].min(), t["target_month"].max(), freq="MS")
    t = t.set_index("target_month").reindex(months).rename_axis("target_month").reset_index()  # gaps break lines

    nc = mean[mean["label"] == REFERENCE].set_index("target_month").reindex(months)
    nc = nc.rename_axis("target_month").reset_index()
    if len(nc):
        ax.fill_between(nc["target_month"], nc["lo80"], nc["hi80"], color=GRAY_BAND, lw=0, step="mid",
                        label="No change, 80% interval")
        ax.plot(nc["target_month"], nc["forecast"], color=GRAY, lw=1.5, ls=(0, (4, 2)), drawstyle="steps-mid",
                label="No change")

    sysd = mean[mean["label"] == system].sort_values("target_month")
    for split, face, lab in (("test", BLUE, "test episode"), ("dev", "white", "development episode")):
        s = sysd[sysd["split"] == split]
        if len(s):
            ax.errorbar(s["target_month"], s["forecast"], yerr=[s["forecast"] - s["lo80"], s["hi80"] - s["forecast"]],
                        fmt="o", ms=5, color=BLUE, mfc=face, mec=BLUE, mew=1.4, ecolor=BLUE, elinewidth=1.6,
                        capsize=0, label=f"{display_name(system)}, 80% interval ({lab})", zorder=3)

    ax.plot(t["target_month"], t["actual"], color=INK, lw=2, marker="o", ms=3, label="First release", zorder=4)

    ax.set_ylabel("Unemployment rate, first release (%)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    n_sys = sysd["target_month"].nunique()
    n_ep = int(t["actual"].notna().sum())
    note = (f"{display_name(system)}: {n_sys} of {n_ep} episodes; hollow markers are development episodes. "
            "Gap: October 2025 had no first release.")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5, ncol=2)
    ax.text(0, -0.36, note, transform=ax.transAxes, fontsize=7.5, color=INK_2, va="top")
    files = _save(fig, out, "F3_timeline")
    plt.close(fig)
    return files


def f4_cost_accuracy(table: pd.DataFrame, out: Path, split_name: str) -> tuple[list[str], pd.DataFrame]:
    """Tokens per forecast against MAE, one point per system, on episodes every system shares."""
    plt = _plt()
    pts = table[["system", "episodes", "mae", "tokens_per_forecast", "calls_per_forecast"]].copy()
    pts["name"] = pts["system"].map(display_name)
    pts["baseline"] = pts["system"].isin(BASELINES)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for is_base, color in ((True, GRAY), (False, BLUE)):
        s = pts[pts["baseline"] == is_base]
        ax.scatter(s["tokens_per_forecast"], s["mae"], s=46, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3, label="Statistical / TS model (no LLM)" if is_base else "LLM system")

    # Direct labels, nudged apart vertically where points sit close together.
    xmax = max(pts["tokens_per_forecast"].max(), 1)
    span = (pts["mae"].max() - pts["mae"].min()) or 0.01
    gap = span * 0.09
    placed: list[tuple[float, float]] = []
    for _, r in pts.sort_values("mae").iterrows():
        y = r["mae"]
        for px, py in placed:
            if abs(px - r["tokens_per_forecast"]) < xmax * 0.15 and abs(py - y) < gap:
                y = py + gap
        placed.append((r["tokens_per_forecast"], y))
        right = r["tokens_per_forecast"] < xmax * 0.75
        ax.text(r["tokens_per_forecast"] + (xmax * 0.025 if right else -xmax * 0.025), y, r["name"],
                fontsize=7.5, color=INK, va="center", ha="left" if right else "right")

    ax.set_xlabel("LLM tokens per forecast")
    ax.set_ylabel("MAE (percentage points)")
    ax.set_xlim(-xmax * 0.05, xmax * 1.12)
    lo, hi = pts["mae"].min(), pts["mae"].max()
    ax.set_ylim(lo - span * 0.25, hi + span * 0.35)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}"))
    n = int(pts["episodes"].min())
    ax.text(0, -0.2, f"{n} {split_name} episodes, the same for every system.",
            transform=ax.transAxes, fontsize=7.5, color=INK_2, va="top")
    ax.legend(loc="lower right", fontsize=7.5)
    files = _save(fig, out, "F4_cost_accuracy")
    plt.close(fig)
    return files, pts


# ---- exhibits ---------------------------------------------------------------------

def build(run_paths, out: Path, truth_path: Path = EPISODES_PATH, baselines=None,
          f3_system: str = "panel") -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    baselines = BASELINE_RUNS if baselines is None else [Path(b) for b in baselines]
    inputs = [Path(p) for p in run_paths] + baselines
    runs = load_runs(inputs)
    truth = load_truth(truth_path)
    splits = episode_splits(truth_path)
    df = scored(runs, truth, splits)

    written = []
    tables = {}
    md = ["# T1: accuracy, intervals and cost", ""]
    for split, title in (("all", "All episodes"), ("test", "Test episodes (not used in development)"),
                         ("dev", "Development episodes (the pilot)")):
        tab = t1(df, split)
        tables[split] = tab
        if not tab.empty:
            tab.round(4).to_csv(out / f"T1_{split}.csv", index=False)
            written.append(f"T1_{split}.csv")
        md.append(t1_markdown(tab, title))
    (out / "T1.md").write_text("\n".join(md))
    written.append("T1.md")

    written += f3_timeline(df, truth, splits, out, system=f3_system)

    # F4 on the largest split where every system has every episode.
    labels = df["label"].unique()
    f4_split, f4_table = None, None
    for split in ("all", "test", "dev"):
        part = df if split == "all" else df[df["split"] == split]
        per = part.groupby("label")["target_month"].nunique()
        shared = set.intersection(*(set(part.loc[part["label"] == l, "target_month"]) for l in labels)) \
            if all(l in per.index for l in labels) else set()
        if shared:
            f4_split, f4_table = split, t1(part[part["target_month"].isin(shared)], "all")
            break
    if f4_table is not None:
        kinds = set(splits.loc[splits["target_month"].isin(shared), "split"])
        name = {frozenset({"dev"}): "development", frozenset({"test"}): "test"}.get(frozenset(kinds), "scored")
        files, pts = f4_cost_accuracy(f4_table, out, name)
        pts.round(4).to_csv(out / "F4_points.csv", index=False)
        written += files + ["F4_points.csv"]

    # EXHIBITS from the faithfulness results (F1, F2, T2) are added here by their owner.

    files_in = [f for p in inputs for f in _run_files(p)] + [Path(truth_path)]
    manifest = {
        "inputs": {str(f.relative_to(REPO_ROOT) if f.is_absolute() and REPO_ROOT in f.parents else f):
                   _sha256(f) for f in files_in},
        "systems": sorted(labels, key=_order_key),
        "episodes": {s: int((splits["split"] == s).sum()) for s in ("dev", "test")},
        "scored_episodes": int(df["target_month"].nunique()),
        "f3_system": f3_system,
        "f4_split": f4_split,
        "written": written,
    }
    (out / "figures.json").write_text(json.dumps(manifest, indent=2))
    return {"tables": tables, "manifest": manifest, "out": out}


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description="Build T1, F3 and F4 from saved runs")
    p.add_argument("runs", nargs="+", help="agent run folders (results/final/<run_id>) or runs.jsonl files")
    p.add_argument("--baselines", nargs="*", help="baseline run folders (default: results/forecasts/*-baselines)")
    p.add_argument("--truth", default=str(EPISODES_PATH), help="episodes.csv")
    p.add_argument("--out", help="output folder (default: results/figures/<first run id>)")
    p.add_argument("--f3-system", default="panel", help="system drawn in F3 next to no-change")
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "figures" / Path(args.runs[0]).name
    res = build(args.runs, out, Path(args.truth), args.baselines, args.f3_system)
    print((out / "T1.md").read_text())
    print(f"wrote {len(res['manifest']['written'])} files to {out}")
    return out


if __name__ == "__main__":
    main()
