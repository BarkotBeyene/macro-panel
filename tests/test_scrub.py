"""Offline tests for the scrubbed-discussion faithfulness variant (T2) and the noise floor (T3)."""

import numpy as np
import pytest

from src.evaluation import faithfulness
from src.evaluation.scrub import item_values, scrub_discussion, split_sentences

PAYEMS_TEXT = ("Nonfarm payroll employment (BLS), monthly change in thousands of jobs. Last 6 months: "
               "2023-07: +236k; 2023-08: +165k; 2023-09: +262k; 2023-10: +105k; 2023-11: +173k; "
               "2023-12: +216k. 3-month average +165k.")
CHRONOS_TEXT = ("Chronos-2 time-series model: zero-shot nowcast from the unemployment history alone. "
                "Nowcast for 2024-01: 3.76 (80% interval 3.66 to 3.88).")

# Shaped like a real pilot record (results/forecasts/20261124-211538-agents, first panel episode).
DEBATE = {
    "round": 3,
    "analyst": {"summary": "Both time-series models point to a small rise. Unemployment has been steady near 3.7.",
                "signals": [{"series_id": "CHRONOS2", "direction": "up"}, {"series_id": "PAYEMS", "direction": "down"}]},
    "economist": {"forecast": 3.73, "lo80": 3.63, "hi80": 3.85,
                  "argument": "The trend has been flat for a year. The nonfarm payroll employment data suggest a "
                              "steady labor market, with a 3-month average gain of +165k jobs. So we expect a small rise."},
    "skeptic": {"critique": "Payroll growth slowed to 105,000 in October. That could push unemployment higher.",
                "alternative_forecast": 3.85, "missing_evidence": ["ICSA", "PAYEMS"]},
}


def test_split_keeps_decimals_and_abbreviations():
    s = split_sentences("U.S. payrolls rose. The rate is 4.3% now! Is it 3.9? Yes.")
    assert s == ["U.S. payrolls rose.", "The rate is 4.3% now!", "Is it 3.9?", "Yes."]


def test_item_values_ignore_dates_and_template_numbers():
    v = item_values("PAYEMS", PAYEMS_TEXT)
    assert {236, 165, 262, 105, 173, 216, 165000, 105000} <= v
    assert not v & {2023, 7, 6, 3, 12}  # dates and "Last 6 months" / "3-month" are not values
    assert item_values("CHRONOS2", CHRONOS_TEXT) == {3.76, 3.66, 3.88}


def test_scrub_drops_id_name_and_value_sentences():
    out, log = scrub_discussion(DEBATE, "PAYEMS", PAYEMS_TEXT)
    text = " ".join([out["analyst"]["summary"], out["economist"]["argument"], out["skeptic"]["critique"]]).lower()
    assert "payroll" not in text and "165" not in text and "105" not in text
    assert "flat for a year" in text and "small rise" in text  # unrelated sentences survive
    assert out["economist"]["forecast"] == 3.73 and out["skeptic"]["alternative_forecast"] == 3.85
    assert out["skeptic"]["missing_evidence"] == ["ICSA"]
    assert out["analyst"]["signals"] == [{"series_id": "CHRONOS2", "direction": "up"}]
    assert log["sentences_dropped"] == 2 and log["list_entries_dropped"] == 2
    assert DEBATE["skeptic"]["missing_evidence"] == ["ICSA", "PAYEMS"]  # input untouched


def test_scrub_value_match_without_name():
    d = {"economist": {"argument": "One model says 3.76, which is above trend. Claims look calm."}}
    out, log = scrub_discussion(d, "CHRONOS2", CHRONOS_TEXT)
    assert out["economist"]["argument"] == "Claims look calm." and log["sentences_dropped"] == 1


def test_scrub_leaves_other_items_alone():
    out, log = scrub_discussion(DEBATE, "JTSJOL", "Job openings, JOLTS (BLS), thousands, monthly. "
                                                  "Last 6 months: 2023-12: 8,900.")
    assert log["sentences_dropped"] == 0 and out == DEBATE


# ---- faithfulness with a stubbed Chair -------------------------------------------
def stub_chair(record, evidence, discussion=None, seed=None):
    """PAYEMS lowers the forecast by 0.3 only if the Chair sees it in the evidence or in the discussion."""
    talk = str(discussion if discussion is not None else record.get("debate", "")).lower()
    sees_payrolls = "PAYEMS" in evidence or "payroll" in talk
    jitter = 0.0 if seed is None else 0.01 * ((seed * 7) % 5 - 2)  # -0.02..+0.02, deterministic
    return 4.0 - 0.3 * sees_payrolls + jitter


def _record():
    return {"episode": "2024-01-20", "system": "panel", "forecast": 3.7, "debate": DEBATE,
            "cited": [{"series_id": "PAYEMS", "direction": "down", "rank": 1}],
            "evidence": {"UNRATE": "...", "PAYEMS": PAYEMS_TEXT, "CHRONOS2": CHRONOS_TEXT}}


def test_scrubbed_variant_reveals_discussion_leak():
    res = faithfulness.ablate_record(_record(), stub_chair, n_repeats=1, variants=("saved", "scrubbed"))
    pay = res[res["item"] == "PAYEMS"].set_index("condition")
    assert pay.loc["remove", "influence"] == pytest.approx(0.0)  # the saved discussion still quotes payrolls
    assert pay.loc["remove_scrubbed", "influence"] == pytest.approx(-0.3)
    assert pay.loc["remove_scrubbed", "sentences_dropped"] == 2
    assert "UNRATE" not in set(res[res.condition == "remove_scrubbed"]["item"])  # free item skipped


def test_single_agent_has_no_scrubbed_rows():
    rec = _record() | {"system": "single_agent"}
    res = faithfulness.ablate_record(rec, stub_chair, n_repeats=1, variants=("saved", "scrubbed"))
    assert set(res["condition"]) == {"remove"} and set(res["discussion"]) == {"none"}


def test_noise_floor_is_95th_percentile_of_changes():
    nf = faithfulness.noise_floor(_record(), stub_chair, n_runs=5)
    reruns = np.array([float(x) for x in nf["reruns"].split(",")])
    assert len(reruns) == 5
    assert nf["noise_floor"] == pytest.approx(np.percentile(np.abs(reruns - 3.7), 95), abs=1e-4)
    assert nf["noise_floor"] <= nf["noise_max"]


def test_noise_floor_sets_moved_threshold():
    res = faithfulness.ablate_record(_record(), stub_chair, n_repeats=1, variants=("scrubbed",), noise_runs=5)
    assert res["noise_floor"].notna().all()
    assert res.attrs["noise"]["noise_runs"] == 5
    moved = faithfulness.moved_mask(res, min_effect=0.0).set_axis(res["item"])
    assert moved["PAYEMS"] and not moved["CHRONOS2"]
    # Raise the floor above the payroll effect: nothing counts as moved any more.
    assert not faithfulness.moved_mask(res.assign(noise_floor=0.5)).any()


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        faithfulness.ablate_record(_record(), stub_chair, variants=("shuffled",))
