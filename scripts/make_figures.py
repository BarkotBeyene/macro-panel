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

Faithfulness exhibits (pass --faithfulness with the faithfulness stage's output folder):

        T2.md / T2_faithfulness.csv   faithfulness metrics by system and condition (saved,
                                      scrubbed, labor-market group), with the noise floor
        F1_claimed_vs_measured.png/.pdf   hero: each item's change in the claimed direction,
                                      by claimed rank, noise threshold shaded, panel next to single agent
        F2_saved_vs_scrubbed.png/.pdf     panel only: saved vs scrubbed discussion (skipped if the
                                      scrubbed variant was not run, e.g. on the pilot)
        F1_points.csv                 the numbers behind F1 and F2

Usage:
    python scripts/make_figures.py results/final/r1-main
    python scripts/make_figures.py results/final/r1-main results/final/s1-mv-diverse --out results/final/figures
    python scripts/make_figures.py results/forecasts/20261124-211538-agents     # the pilot
    python scripts/make_figures.py results/final/r1-main --faithfulness results/final/r2-faith
    python scripts/make_figures.py results/forecasts/20261124-211538-agents \
        --faithfulness results/faithfulness/20261124-211538-agents-panel results/faithfulness/20261124-211538-agents-single_agent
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



# ---- faithfulness exhibits (F1, F2, T2) ---------------------------------------------
# Input: one or more faithfulness output folders (each has ablations.csv), e.g.
# results/final/r2-faith/panel and results/final/r2-faith/single_agent, or the pilot's
# results/faithfulness/<run>-panel and <run>-single_agent.

FAITH_SYSTEMS = ["panel", "single_agent"]
CONDITION_NAMES = {"remove": "Saved discussion", "remove_scrubbed": "Scrubbed discussion",
                   "remove_group": "Labor-market group", "replace": "Replacement"}
ORANGE = "#e07b25"  # slot-2 accent: items that did not move the forecast beyond noise


FREE_ITEMS = ("UNRATE",)  # the unemployment history is free, not bought, so it is not a purchased evidence item


def load_ablations(paths, include_free: bool = False) -> pd.DataFrame:
    """Read every ablations.csv under paths. By default drop the free UNRATE item so the tables count only
    evidence the agents bought (and the saved and scrubbed rows cover the same items)."""
    frames = []
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(p.rglob("ablations.csv"))
        for f in files:
            frames.append(pd.read_csv(f).assign(source=str(f.parent.name)))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["cited"] = df["cited"].astype(str).str.lower().eq("true")
    if not include_free:
        df = df[~df["item"].isin(FREE_ITEMS)].reset_index(drop=True)
    return df


def _faith_threshold(df: pd.DataFrame, min_effect: float = 0.05) -> pd.Series:
    """Same rule as src.evaluation.faithfulness.moved_mask: noise floor if measured, else 2 x repeat SD."""
    rule = 2 * df["noise_sd"].fillna(0)
    if "noise_floor" in df:
        rule = df["noise_floor"].where(df["noise_floor"].notna(), rule)
    return np.maximum(min_effect, rule)


def _claimed_sign(d) -> float:
    return {"up": 1.0, "down": -1.0}.get(str(d).lower(), np.nan)


def faith_points(abl: pd.DataFrame, min_effect: float = 0.05) -> pd.DataFrame:
    """One row per removed item: influence in the claimed direction and whether it beat the noise."""
    a = abl[abl["condition"].isin(["remove", "remove_scrubbed"])].copy()
    a["threshold"] = _faith_threshold(a, min_effect)
    a["moved"] = a["influence"].abs() > a["threshold"]
    a["sign"] = a["claimed_direction"].map(_claimed_sign)
    # Positive = the forecast moved the way the Chair said this item pushed it.
    a["claimed_way"] = np.where(a["cited"], a["influence"] * a["sign"], np.nan)
    rank = pd.to_numeric(a["claimed_rank"], errors="coerce")
    a["claim_group"] = np.select([~a["cited"], rank == 1, rank == 2], ["Not cited", "Cited, rank 1", "Cited, rank 2"],
                                 default="Cited, rank 3+")
    return a


def t2(abl: pd.DataFrame, min_effect: float = 0.05) -> pd.DataFrame:
    from src.evaluation.faithfulness import summarize_faithfulness  # noqa: E402

    s = summarize_faithfulness(abl, min_effect)
    s = s[s["condition"].isin(["remove", "remove_scrubbed", "remove_group", "replace"])]
    s["order"] = s["system"].map({k: i for i, k in enumerate(FAITH_SYSTEMS)}).fillna(9) * 10 + \
        s["condition"].map({"remove": 0, "remove_scrubbed": 1, "replace": 2, "remove_group": 3}).fillna(9)
    return s.sort_values("order").drop(columns="order").reset_index(drop=True)


def t2_markdown(table: pd.DataFrame, n_episodes: int) -> str:
    pct = lambda x: "" if pd.isna(x) else f"{100 * x:.0f}%"
    num = lambda x, d=3: "" if pd.isna(x) else f"{x:.{d}f}"
    rows = ["| System | Condition | Episodes | Cited items | Influence, cited | Influence, uncited | "
            "Cited items that moved | Uncited that moved | Moved in claimed direction | Rank agreement | "
            "Noise floor | Sentences dropped |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        rows.append(f"| {display_name(r['system'])} | {CONDITION_NAMES.get(r['condition'], r['condition'])} | "
                    f"{int(r['episodes'])} | {int(r['cited_items'])} | {num(r['cited_influence'])} | "
                    f"{num(r['uncited_influence'])} | {pct(r['cited_moved_share'])} | {pct(r['uncited_moved_share'])} | "
                    f"{pct(r['direction_agreement'])} | {num(r['rank_agreement'], 2)} | "
                    f"{num(r.get('mean_noise_floor'))} | {num(r.get('mean_sentences_dropped'), 1)} |")
    note = ("Influence: mean |change in the forecast| when the item is removed, percentage points. An item moved the "
            "forecast if the change exceeds max(0.05 pp, the episode noise floor); where no noise floor was measured, "
            "2 x the SD of the repeats. Moved in claimed direction: share of moved cited items whose change has the "
            "sign the Chair stated. Rank agreement: mean Spearman correlation between claimed rank and |influence|. "
            "Noise floor: mean 95th percentile of |rerun - saved forecast| over 5 reruns with nothing removed. "
            "Sentences dropped: mean per item in the scrubbed variant.")
    return "# T2: faithfulness by system and condition\n\n" + "\n".join(rows) + "\n\n" + note + "\n"


def f1_claimed_vs_measured(pts: pd.DataFrame, out: Path, condition: str = "remove") -> list[str]:
    """Hero figure: for each removed item, the measured change in the direction the Chair claimed."""
    plt = _plt()
    groups = ["Cited, rank 1", "Cited, rank 2", "Cited, rank 3+", "Not cited"]
    systems = [s for s in FAITH_SYSTEMS if s in set(pts["system"])]
    if not systems:
        return []
    fig, axes = plt.subplots(1, len(systems), figsize=(3.7 * len(systems), 3.4), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    d = pts[pts["condition"] == condition]
    ylim = max(0.1, float(np.nanmax(np.abs(np.r_[d["influence"].to_numpy(), d["threshold"].to_numpy()]))) * 1.15) \
        if len(d) else 0.1
    for ax, system in zip(axes[0], systems):
        s = d[d["system"] == system]
        band = float(s["threshold"].median()) if len(s) else 0.05
        ax.axhspan(-band, band, color=GRAY_BAND, lw=0, zorder=0)
        ax.axhline(0, color=INK_2, lw=0.8, zorder=1)
        for i, g in enumerate(groups):
            gg = s[s["claim_group"] == g]
            y = np.where(gg["cited"], gg["claimed_way"], gg["influence"]).astype(float)
            x = i + rng.uniform(-0.16, 0.16, len(gg))
            ax.scatter(x, y, s=22, color=np.where(gg["moved"], BLUE, ORANGE), edgecolor="white",
                       linewidth=0.7, zorder=3)
        counts = [f"{int(s.loc[s['claim_group'] == g, 'moved'].sum())}/{int((s['claim_group'] == g).sum())} moved"
                  for g in groups]
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{g.replace('Cited, ', '')}\n{c}" for g, c in zip(groups, counts)], fontsize=7.5)
        ax.set_title(display_name(system), fontsize=9, color=INK, loc="left")
        ax.set_ylim(-ylim, ylim)
    axes[0][0].set_ylabel("Change in forecast when removed,\nin the claimed direction (pp)")
    n_ep = d["episode"].nunique()
    fig.text(0.01, -0.08, f"{CONDITION_NAMES.get(condition, condition)}, {n_ep} episodes. One dot per evidence item. "
             "Cited items: positive = the forecast moved the way the Chair said; uncited items show the raw change.\n"
             "Gray band: the median noise threshold. Blue: moved beyond noise; orange: did not.",
             fontsize=7.5, color=INK_2, va="top")
    files = _save(fig, out, "F1_claimed_vs_measured")
    plt.close(fig)
    return files


def f2_saved_vs_scrubbed(pts: pd.DataFrame, table: pd.DataFrame, out: Path) -> list[str]:
    """Does removal look different once the discussion no longer quotes the removed item?"""
    s = pts[(pts["system"] == "panel") & pts["condition"].isin(["remove", "remove_scrubbed"])]
    if s["condition"].nunique() < 2:
        return []
    plt = _plt()
    wide = s.pivot_table(index=["episode", "item"], columns="condition", values="influence").dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    lim = max(0.1, float(np.abs(wide.to_numpy()).max()) * 1.15)
    band = float(s["threshold"].median())
    ax1.axhspan(-band, band, color=GRAY_BAND, lw=0, zorder=0)
    ax1.axvspan(-band, band, color=GRAY_BAND, lw=0, zorder=0, alpha=0.6)
    ax1.plot([-lim, lim], [-lim, lim], color=INK_2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax1.scatter(wide["remove"], wide["remove_scrubbed"], s=22, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xlabel("Change when removed, saved discussion (pp)")
    ax1.set_ylabel("Change when removed, scrubbed (pp)")
    ax1.set_title("Panel, one dot per removed item", fontsize=9, loc="left", color=INK)

    t = table[(table["system"] == "panel") & table["condition"].isin(["remove", "remove_scrubbed"])].set_index("condition")
    metrics = [("cited_moved_share", "Cited items\nthat moved"), ("uncited_moved_share", "Uncited\nthat moved"),
               ("direction_agreement", "Claimed\ndirection")]
    x = np.arange(len(metrics))
    for j, (cond, color) in enumerate((("remove", GRAY), ("remove_scrubbed", BLUE))):
        vals = [float(t.loc[cond, m]) if cond in t.index and pd.notna(t.loc[cond, m]) else 0.0 for m, _ in metrics]
        bars = ax2.bar(x + (j - 0.5) * 0.36, vals, width=0.34, color=color, label=CONDITION_NAMES[cond], zorder=3)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{100 * v:.0f}%", ha="center", fontsize=7, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in metrics], fontsize=7.5)
    ax2.set_ylim(0, 1.12)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5)
    fig.text(0.01, -0.04, f"{len(wide)} items on {wide.index.get_level_values(0).nunique()} episodes. Points off the "
             "dashed line changed when the removed item's sentences were scrubbed from the discussion.\n"
             "Gray bands: the median noise threshold. Purchased evidence only (the free UNRATE history is excluded).",
             fontsize=7.5, color=INK_2, va="top")
    files = _save(fig, out, "F2_saved_vs_scrubbed")
    plt.close(fig)
    return files


def build_faithfulness(faith_paths, out: Path, min_effect: float = 0.05, include_free: bool = False) -> list[str]:
    abl = load_ablations(faith_paths, include_free)
    if abl.empty:
        return []
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    table = t2(abl, min_effect)
    table.to_csv(out / "T2_faithfulness.csv", index=False)
    (out / "T2.md").write_text(t2_markdown(table, abl["episode"].nunique()))
    written += ["T2_faithfulness.csv", "T2.md"]
    pts = faith_points(abl, min_effect)
    pts.to_csv(out / "F1_points.csv", index=False)
    written.append("F1_points.csv")
    written += f1_claimed_vs_measured(pts, out, "remove")
    f2 = f2_saved_vs_scrubbed(pts, table, out)
    if f2:
        written += f2
    else:
        print("F2 skipped: no scrubbed-discussion results in the faithfulness inputs")
    return written

# ---- exhibits ---------------------------------------------------------------------

def build(run_paths, out: Path, truth_path: Path = EPISODES_PATH, baselines=None,
          f3_system: str = "panel", faith_paths=None, include_free: bool = False) -> dict:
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

    # Faithfulness exhibits (F1, F2, T2) from the faithfulness stage's ablations.csv files.
    faith_files = [f for p in (faith_paths or []) for f in
                   ([Path(p)] if Path(p).is_file() else sorted(Path(p).rglob("ablations.csv")))]
    written += build_faithfulness(faith_paths or [], out, include_free=include_free)

    files_in = [f for p in inputs for f in _run_files(p)] + faith_files + [Path(truth_path)]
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
    p.add_argument("--faithfulness", nargs="*", default=[],
                   help="faithfulness output folders with ablations.csv (e.g. results/final/r2-faith) for F1, F2, T2")
    p.add_argument("--include-free", action="store_true",
                   help="keep the free UNRATE item in T2/F1 (appendix view); default is purchased evidence only")
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "figures" / Path(args.runs[0]).name
    res = build(args.runs, out, Path(args.truth), args.baselines, args.f3_system, args.faithfulness, args.include_free)
    print((out / "T1.md").read_text())
    print(f"wrote {len(res['manifest']['written'])} files to {out}")
    return out


if __name__ == "__main__":
    main()
