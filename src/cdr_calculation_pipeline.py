"""
Part 2: CDR Calculation Pipeline
"""

import math
from datetime import datetime, date as date_type

import numpy as np
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_CONFIG = {
    "GNG": {
        "rock_application_date": datetime(2024, 10, 15),
        "max_pair_dist_m":  500,
        "ti_dev_threshold": 0.20,
        "soil_mass_t_ha":  2600,
        "lab_cv":          0.02,    # ICP-OES coefficient of variation (~2%)
        "n_bootstrap":    10_000,
        "cdr_warn_max":   10.0,     # t CO₂/ha — above this we warn (real-world bound)
    }
}

MOLAR_CA  = 40.08
MOLAR_MG  = 24.31
MOLAR_CO2 = 44.01
TODAY     = date_type(2026, 3, 17)

# ─────────────────────────────────────────────────────────────────────────────


# ── Stage 1: Ingest ───────────────────────────────────────────────────────────

def load_data(samples_path="data/samples.csv", lab_path="data/lab_results.csv"):
    samples = pd.read_csv(samples_path)
    lab     = pd.read_csv(lab_path)
    samples["date"] = pd.to_datetime(samples["date"], errors="coerce")
    for col in ("barcode", "collector", "sample_id", "plot_type", "type"):
        samples[col] = samples[col].fillna("").astype(str).str.strip()
    lab["barcode"] = lab["barcode"].astype(str).str.strip()
    return samples.merge(lab, on="barcode", how="left")


# ── Stage 2: Pre-filter ───────────────────────────────────────────────────────

def eligible_baselines(bl_all, cfg):
    
    """
    Remove baselines that cannot safely act as pre-deployment references.
    """
    skips = []
    mask  = pd.Series(True, index=bl_all.index)

    for row in bl_all.itertuples():
        reasons = []
        if pd.isna(row.Ti_ppm) or pd.isna(row.Ca_ppm) or pd.isna(row.Mg_ppm):
            reasons.append("missing lab data")
        elif row.Ti_ppm <= 0:
            reasons.append(f"Ti = {row.Ti_ppm} ≤ 0")
        if float(row.lat) == 0.0 and float(row.lon) == 0.0:
            reasons.append("GPS = (0, 0)")
        if pd.notna(row.date) and row.date > cfg["rock_application_date"]:
            reasons.append(
                f"date {row.date.date()} after rock application "
                f"{cfg['rock_application_date'].date()}"
            )
        if reasons:
            mask[row.Index] = False
            skips.append((row.sample_id, "; ".join(reasons)))

    return bl_all[mask], skips


def eligible_monitoring(mon_all, latest_baseline_date=None):
    """
    Remove monitoring samples that cannot be correctly paired or computed.
    """
    skips = []
    mask  = pd.Series(True, index=mon_all.index)

    for row in mon_all.itertuples():
        reasons = []
        if pd.isna(row.Ti_ppm) or pd.isna(row.Ca_ppm) or pd.isna(row.Mg_ppm):
            reasons.append(
                "no barcode → no lab result" if not row.barcode else "missing lab data"
            )
        elif row.Ti_ppm <= 0:
            reasons.append(f"Ti = {row.Ti_ppm} ≤ 0")
        if float(row.lat) == 0.0 and float(row.lon) == 0.0:
            reasons.append("GPS = (0, 0)")
        if pd.notna(row.date) and row.date.date() > TODAY:
            reasons.append(f"future date {row.date.date()}")
        if (latest_baseline_date is not None
                and pd.notna(row.date)
                and row.date < latest_baseline_date):
            reasons.append(
                f"monitoring date {row.date.date()} precedes "
                f"latest baseline {latest_baseline_date.date()}"
            )
        if reasons:
            mask[row.Index] = False
            skips.append((row.sample_id, "; ".join(reasons)))

    return mon_all[mask], skips


# ── Stage 3: Pair ─────────────────────────────────────────────────────────────

def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres."""
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def greedy_pair(bl, mon, max_dist_m):
    """
    Greedy 1:1 nearest-neighbour pairing within max_dist_m.
    Returns a list of pair dicts, one per matched monitoring sample.
    """
    if bl.empty or mon.empty:
        return []

    # All (distance, monitoring index, baseline index) within threshold

    candidates = [
        (haversine_m(mr.lat, mr.lon, br.lat, br.lon), mi, bi)
        for mi, mr in enumerate(mon.itertuples(index=False))
        for bi, br in enumerate(bl.itertuples(index=False))
        if haversine_m(mr.lat, mr.lon, br.lat, br.lon) <= max_dist_m
    ]
    candidates.sort()  # ascending distance — closest first

    assigned_mon: set[int] = set()
    assigned_bl:  set[int] = set()
    pairs = []

    for dist_m, mon_i, bl_i in candidates:
        if mon_i in assigned_mon or bl_i in assigned_bl:
            continue
        mr = mon.iloc[mon_i]
        br = bl.iloc[bl_i]
        pairs.append({
            "mon_id":          mr["sample_id"],
            "bl_id":           br["sample_id"],
            "dist_m":          dist_m,
            "ti_difference":   abs(mr["Ti_ppm"] - br["Ti_ppm"]),
            "baseline_date":   br["date"],
            "monitoring_date": mr["date"],
        })
        assigned_mon.add(mon_i)
        assigned_bl.add(bl_i)

    return pairs


# ── Stage 4: Validate ─────────────────────────────────────────────────────────

def validate_pair(bl, mon, dist_m, cfg):
    """
    Gate checks that must all pass before CDR is computed.
    Returns (is_valid, [list of rejection reasons]).
    """
    reasons = []

    if dist_m > cfg["max_pair_dist_m"]:
        reasons.append(f"distance {dist_m:,.0f} m > {cfg['max_pair_dist_m']} m")

    if str(bl.get("status", "")).lower() == "flagged":
        reasons.append("baseline status='flagged'")
    if str(mon.get("status", "")).lower() == "flagged":
        reasons.append("monitoring status='flagged'")

    ti_bl, ti_mon = bl["Ti_ppm"], mon["Ti_ppm"]
    if pd.notna(ti_bl) and pd.notna(ti_mon) and ti_bl > 0:
        dev = abs(ti_mon - ti_bl) / ti_bl
        if dev > cfg["ti_dev_threshold"]:
            reasons.append(
                f"Ti deviation {dev:.1%} > {cfg['ti_dev_threshold']:.0%} "
                f"(bl={ti_bl:.0f}, mon={ti_mon:.0f})"
            )

    bl_date  = pd.to_datetime(bl["date"])
    mon_date = pd.to_datetime(mon["date"])
    if pd.notna(bl_date) and pd.notna(mon_date) and mon_date <= bl_date:
        reasons.append(
            f"monitoring date {mon_date.date()} not after "
            f"baseline date {bl_date.date()}"
        )

    return len(reasons) == 0, reasons


# ── Stage 5: Compute ──────────────────────────────────────────────────────────
# CDR formula exactly as specified in the assignment:
#
#   Enrichment_X = (X_mon / Ti_mon) − (X_bl / Ti_bl)
#   ΔX_ppm       = Enrichment_X × Ti_mon
#   CDR_X (mol)  = (ΔX_ppm / MolarMass_X) × 2    [2 mol CO₂ per mol Ca or Mg]
#   CDR (t/ha)   = (CDR_Ca + CDR_Mg) × 44.01 × soil_mass / 1e6

def compute_cdr(bl, mon, soil_mass):
    enrich_ca = (mon["Ca_ppm"] / mon["Ti_ppm"]) - (bl["Ca_ppm"] / bl["Ti_ppm"])
    delta_ca  = enrich_ca * mon["Ti_ppm"]
    enrich_mg = (mon["Mg_ppm"] / mon["Ti_ppm"]) - (bl["Mg_ppm"] / bl["Ti_ppm"])
    delta_mg  = enrich_mg * mon["Ti_ppm"]
    cdr_ca    = (delta_ca / MOLAR_CA) * 2
    cdr_mg    = (delta_mg / MOLAR_MG) * 2
    cdr_total = (cdr_ca + cdr_mg) * MOLAR_CO2 * soil_mass / 1e6
    return {
        "delta_ca": delta_ca, "delta_mg": delta_mg,
        "cdr_ca": cdr_ca, "cdr_mg": cdr_mg, "cdr_total": cdr_total,
    }


# ── Stage 6: Aggregate ────────────────────────────────────────────────────────

def t_dist_ci(cdr_vals):
    """
    95% CI using the t-distribution, as specified in the assignment.
    Returns (lo, hi) or None if n < 3 (not computable with fewer samples).
    """
    n = len(cdr_vals)
    if n < 3:
        return None
    import math
    mean = sum(cdr_vals) / n
    std  = (sum((x - mean) ** 2 for x in cdr_vals) / (n - 1)) ** 0.5
    se   = std / math.sqrt(n)

    # t critical value for 95% two-tailed, df = n-1 (lookup table for small n)

    t_crit = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
              8: 2.306, 9: 2.262, 10: 2.228}.get(n - 1, 1.96)
    return mean - t_crit * se, mean + t_crit * se


def bootstrap_cdr_ci(valid_pairs, cfg):
    """
    Additional CI via bootstrap resampling with ICP-OES analytical noise.
    Each iteration resamples pairs and perturbs element concentrations by
    Gaussian noise at CV=2% (typical ICP-OES precision), propagating
    instrument uncertainty through the full CDR formula.
    """
    """Return (2.5th percentile, 97.5th percentile) of bootstrapped mean CDR."""
    rng   = np.random.default_rng(seed=42)
    n     = len(valid_pairs)
    elems = ("Ca_ppm", "Mg_ppm", "Ti_ppm")

    boot_means = np.empty(cfg["n_bootstrap"])
    for b in range(cfg["n_bootstrap"]):
        sample = [valid_pairs[i] for i in rng.integers(0, n, size=n)]
        cdrs   = []
        for p in sample:
            noisy_bl  = {e: p["bl"][e]  * (1 + rng.normal(0, cfg["lab_cv"])) for e in elems}
            noisy_mon = {e: p["mon"][e] * (1 + rng.normal(0, cfg["lab_cv"])) for e in elems}
            cdrs.append(compute_cdr(noisy_bl, noisy_mon, cfg["soil_mass_t_ha"])["cdr_total"])
        boot_means[b] = np.mean(cdrs)

    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def print_cdr_summary(valid_data, n_attempted, plot_type, cfg):

    """
    Print CDR results and project summary for one plot type.
    """
    print(f"\n=== CDR RESULTS ({plot_type.upper()}) ===")
    if not valid_data:
        print("No valid pairs.")
        return

    for i, r in enumerate(valid_data, 1):
        cdr  = r["cdr_total"]
        note = "  [above real-world range — synthetic data]" if cdr > cfg["cdr_warn_max"] else ""
        print(f"Pair {i}: CDR_Ca = {r['cdr_ca']:.2f}  "
              f"CDR_Mg = {r['cdr_mg']:.2f}  "
              f"Total = {cdr:.2f} t CO2/ha{note}")

    cdr_vals = [r["cdr_total"] for r in valid_data]
    n        = len(cdr_vals)
    mean     = np.mean(cdr_vals)
    std      = np.std(cdr_vals, ddof=1) if n > 1 else 0.0
    t_ci     = t_dist_ci(cdr_vals)
    b_lo, b_hi = bootstrap_cdr_ci(valid_data, cfg)

    print(f"\n=== PROJECT SUMMARY ({plot_type.upper()}) ===")
    print(f"Valid pairs : {n} / {n_attempted}")
    print(f"Mean CDR    : {mean:.2f} t CO2/ha")
    print(f"Std dev     : {std:.2f}")
    if t_ci is not None:
        print(f"95% CI (t)  : [{t_ci[0]:.2f}, {t_ci[1]:.2f}]")
    else:
        print(f"95% CI (t)  : insufficient samples (n={n}, need ≥ 3)")
    print(f"95% CI (bootstrap, n=10k, CV=2%) : [{b_lo:.2f}, {b_hi:.2f}]")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(project_id="GNG"):
    """
    Run the full CDR pipeline. Prints a structured report and returns
    (pair_table DataFrame, summary dict) for downstream use.
    """
    cfg  = PROJECT_CONFIG[project_id]
    data = load_data()

    print(f"\n=== CDR PIPELINE ===")
    print(f"Rock application date : {cfg['rock_application_date'].date()}")

    all_pair_rows                      = []
    trt_cdr_data: list[dict]           = []
    ctl_cdr_data: list[dict]           = []
    trt_attempted = ctl_attempted = 0

    for plot_type in ("treatment", "control"):
        bl_all  = data[(data["type"] == "baseline")  & (data["plot_type"] == plot_type)]
        mon_all = data[(data["type"] == "monitoring") & (data["plot_type"] == plot_type)]

        # Pre-filter invalid samples

        bl_use,  bl_skips  = eligible_baselines(bl_all, cfg)
        latest_bl_date     = bl_use["date"].dropna().max() if not bl_use.empty else None
        mon_use, mon_skips = eligible_monitoring(mon_all, latest_baseline_date=latest_bl_date)

        # Print pairing section header + skipped samples

        print(f"\n=== PAIRING ({plot_type.upper()}) ===")
        for sid, reason in bl_skips:
            print(f"SKIP  {sid:<24}  {reason}  [baseline excluded]")
        for sid, reason in mon_skips:
            print(f"SKIP  {sid:<24}  {reason}  [monitoring excluded]")

        # Greedy pairing
        pairs      = greedy_pair(bl_use, mon_use, cfg["max_pair_dist_m"])
        paired_ids = {p["mon_id"] for p in pairs}
        for row in mon_use.itertuples(index=False):
            if row.sample_id not in paired_ids:
                print(f"SKIP  {row.sample_id:<24}  "
                      f"no eligible baseline within {cfg['max_pair_dist_m']} m  [unmatched]")

        # Validate + compute CDR for each pair
        cdr_data_this_plot = trt_cdr_data if plot_type == "treatment" else ctl_cdr_data

        for p in pairs:
            mon_row = mon_use[mon_use["sample_id"] == p["mon_id"]].iloc[0]
            bl_row  = bl_use[bl_use["sample_id"]  == p["bl_id"]].iloc[0]
            valid, reasons = validate_pair(bl_row, mon_row, p["dist_m"], cfg)

            # Build the structured row for pair_table output
            pair_row = {
                "plot_type":         plot_type,
                "bl_id":             p["bl_id"],
                "mon_id":            p["mon_id"],
                "dist_m":            p["dist_m"],
                "ti_difference":     p["ti_difference"],
                "baseline_date":     p["baseline_date"],
                "monitoring_date":   p["monitoring_date"],
                "valid":             valid,
                "rejection_reasons": "; ".join(reasons) if reasons else "",
                "cdr_ca":    None, "cdr_mg":    None, "cdr_total": None,
                "delta_ca":  None, "delta_mg":  None,
            }

            if valid:
                print(f"Pair: {p['bl_id']} <-> {p['mon_id']}  dist={p['dist_m']:.0f}m  VALID")
                result = compute_cdr(bl_row, mon_row, cfg["soil_mass_t_ha"])
                pair_row.update({k: result[k]
                                 for k in ("cdr_ca","cdr_mg","cdr_total","delta_ca","delta_mg")})
                
                # Store raw concentrations for bootstrap noise injection
                cdr_data_this_plot.append({
                    **result,
                    "bl_id":  p["bl_id"],
                    "mon_id": p["mon_id"],
                    "bl":  {e: bl_row[e]  for e in ("Ca_ppm","Mg_ppm","Ti_ppm")},
                    "mon": {e: mon_row[e] for e in ("Ca_ppm","Mg_ppm","Ti_ppm")},
                })
            else:
                print(f"Pair: {p['bl_id']} <-> {p['mon_id']}  "
                      f"dist={p['dist_m']:.0f}m  REJECTED ({'; '.join(reasons)})")

            all_pair_rows.append(pair_row)

        # Track attempted counts for the summary

        n_attempted = len(pairs) + len(mon_skips)
        if plot_type == "treatment":
            trt_attempted = n_attempted
        else:
            ctl_attempted = n_attempted

        print_cdr_summary(cdr_data_this_plot, n_attempted, plot_type, cfg)

    # Control sanity check + net CDR

    ctl_mean = float(np.mean([r["cdr_total"] for r in ctl_cdr_data])) if ctl_cdr_data else 0.0
    trt_mean = float(np.mean([r["cdr_total"] for r in trt_cdr_data])) if trt_cdr_data else None

    print(f"\n=== CONTROL CHECK ===")
    if ctl_cdr_data:
        elevated = "  [ELEVATED — check liming records and ICP-OES calibration drift]" \
                   if ctl_mean > 0.5 else ""
        print(f"Control CDR : {ctl_mean:.2f} t CO2/ha (expect ~0){elevated}")
    else:
        print("Control CDR : no valid control pairs")

    ci_lo_trt = ci_hi_trt = 0.0
    if trt_cdr_data:
        ci_lo_trt, ci_hi_trt = bootstrap_cdr_ci(trt_cdr_data, cfg)
        print(f"Net CDR (treatment − control) : {trt_mean - ctl_mean:.2f} t CO2/ha")
    else:
        print("No valid treatment pairs — net CDR cannot be computed.")
    print()

    # Build structured return values

    pair_table = pd.DataFrame(all_pair_rows) if all_pair_rows else pd.DataFrame()
    trt_cdrs   = [r["cdr_total"] for r in trt_cdr_data]
    ctl_cdrs   = [r["cdr_total"] for r in ctl_cdr_data]
    summary = {
        "valid_treatment_pairs":     len(trt_cdrs),
        "attempted_treatment_pairs": trt_attempted,
        "valid_control_pairs":       len(ctl_cdrs),
        "attempted_control_pairs":   ctl_attempted,
        "mean_treatment_cdr":        float(np.mean(trt_cdrs)) if trt_cdrs else None,
        "std_treatment_cdr":         float(np.std(trt_cdrs, ddof=1)) if len(trt_cdrs) > 1 else 0.0,
        "bootstrap_ci_lo":           ci_lo_trt,
        "bootstrap_ci_hi":           ci_hi_trt,
        "mean_control_cdr":          float(np.mean(ctl_cdrs)) if ctl_cdrs else None,
        "net_cdr":                   (trt_mean - ctl_mean
                                      if trt_mean is not None and ctl_cdrs else None),
    }
    return pair_table, summary


if __name__ == "__main__":
    run_pipeline()  