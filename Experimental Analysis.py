import numpy as np
import pandas as pd
from scipy import stats


def compute_mde(
    mean_rate: float,
    std_rate: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """Computes absolute and relative Minimum Detectable Effect (MDE) for a two-arm pilot."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    mde_abs = (z_alpha + z_beta) * std_rate * np.sqrt(2 / n_per_arm)
    mde_rel_pct = (mde_abs / mean_rate) * 100.0
    return {
        "n_per_arm": n_per_arm,
        "mde_rentals_per_hr": round(float(mde_abs), 2),
        "mde_relative_pct": round(float(mde_rel_pct), 2),
    }


def run_pilot_comparison(
    control_peak_cnt: pd.Series,
    treatment_peak_cnt: pd.Series,
) -> dict:
    """Compares peak-hour demand between control and rebalancing pilot observations."""
    t_stat, p_val = stats.ttest_ind(treatment_peak_cnt, control_peak_cnt, equal_var=False)
    lift_abs = float(treatment_peak_cnt.mean() - control_peak_cnt.mean())
    lift_pct = float((lift_abs / control_peak_cnt.mean()) * 100.0) if control_peak_cnt.mean() else 0.0
    return {
        "control_mean": round(float(control_peak_cnt.mean()), 2),
        "treatment_mean": round(float(treatment_peak_cnt.mean()), 2),
        "lift_rentals_per_hr": round(lift_abs, 2),
        "lift_relative_pct": round(lift_pct, 2),
        "welch_t_stat": round(float(t_stat), 2),
        "p_value": float(p_val),
    }


if __name__ == "__main__":
    hour = pd.read_csv("hour.csv")
    peak_work = hour[(hour["workingday"] == 1) & (hour["hr"].isin([7, 8, 9, 17, 18, 19]))]["cnt"]
    print("Baseline peak mean:", round(float(peak_work.mean()), 2), "| std:", round(float(peak_work.std()), 2))
    print("Power result:", compute_mde(mean_rate=peak_work.mean(), std_rate=peak_work.std(), n_per_arm=200))