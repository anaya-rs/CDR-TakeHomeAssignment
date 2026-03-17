"""
Part 1: Data Quality Checks
"""

import math
from datetime import datetime, date
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
ROCK_APPLICATION_DATE = datetime(2024, 10, 15)
TODAY                 = date(2026, 3, 17)
SPATIAL_OUTLIER_M     = 500
TI_DEVIATION_PCT      = 0.20
ZR_TI_ZSCORE_THRESH   = 3.0

ELEMENT_RANGES = {
    "Ca_ppm": (1_000, 40_000),
    "Mg_ppm": (  500, 15_000),
    "Ti_ppm": (1_000,  5_000),
}

CRITICAL = "CRITICAL"
WARNING  = "WARNING"
# ─────────────────────────────────────────────────────────────────────────────


def haversine_m(lat1, lon1, lat2, lon2):
    """
    Great-circle distance in metres between two lat/lon points.
    """
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_data(samples_path="data/samples.csv", lab_path="data/lab_results.csv"):
    samples = pd.read_csv(samples_path)
    lab     = pd.read_csv(lab_path)
    samples["date"] = pd.to_datetime(samples["date"], errors="coerce")
    for col in ("barcode", "collector", "sample_id", "plot_type", "type"):
        samples[col] = samples[col].fillna("").astype(str).str.strip()
    lab["barcode"] = lab["barcode"].astype(str).str.strip()
    return samples, lab


def sample_id_for_barcode(barcode, samples):
    """
    Return the sample_id for a barcode, or the barcode itself if not found.
    """
    match = samples[samples["barcode"] == barcode]
    return match["sample_id"].values[0] if not match.empty else barcode


# ── Required checks (assignment spec) — all CRITICAL ─────────────────────────

def check_required_fields(samples, flag):
    """
    Required check 1: missing barcode, missing collector, GPS = (0, 0).
    All three are CRITICAL
    """
    for row in samples.itertuples(index=False):
        sid = row.sample_id

        if not row.barcode:
            flag(sid, CRITICAL, "missing_barcode", "No barcode recorded")

        if not row.collector:
            flag(sid, CRITICAL, "missing_collector", "No collector recorded")

        try:
            if float(row.lat) == 0.0 and float(row.lon) == 0.0:
                flag(sid, CRITICAL, "missing_gps", "GPS is (0, 0)")
        except (ValueError, TypeError):
            flag(sid, CRITICAL, "invalid_gps", f"Non-numeric GPS: {row.lat}, {row.lon}")

        if pd.isnull(row.date):
            flag(sid, CRITICAL, "invalid_date", "Date missing or unparseable")


def check_orphan_records(samples, lab, flag):
    """
    Required check 2: lab result with no matching sample, or sample with no lab result.
    Both directions are CRITICAL
    """
    with_barcode    = samples[samples["barcode"] != ""]
    sample_barcodes = set(with_barcode["barcode"])
    lab_barcodes    = set(lab["barcode"])

    for bc in lab_barcodes - sample_barcodes:
        flag(bc, CRITICAL, "orphan_lab_result", "No matching sample in collection log")

    for bc in sample_barcodes - lab_barcodes:
        sid = samples.loc[samples["barcode"] == bc, "sample_id"]
        if not sid.empty:
            flag(sid.values[0], CRITICAL, "orphan_sample", f"Barcode {bc} has no lab result")


def check_baseline_timing(samples, flag):
    """
    Required check 3: baseline collected after rock application date.
    A late baseline compares post-treatment soil to post-treatment soil —
    ΔCa/Mg is suppressed and CDR will be wrong.

    Also flags future dates (likely year typos) and monitoring samples that
    pre-date the latest baseline (ΔCa/Mg calculated in wrong direction).
    These are extensions of the same temporal logic.
    """
    for row in samples.itertuples(index=False):
        if row.type == "baseline" and row.plot_type == "treatment":
            if pd.notna(row.date) and row.date > ROCK_APPLICATION_DATE:
                flag(row.sample_id, CRITICAL, "late_baseline",
                     f"Baseline collected {row.date.date()}, "
                     f"after rock application {ROCK_APPLICATION_DATE.date()}")

    for row in samples.itertuples(index=False):
        if pd.notna(row.date) and row.date.date() > TODAY:
            flag(row.sample_id, CRITICAL, "future_date",
                 f"Collection date {row.date.date()} is in the future")

    bl_rows  = samples[samples["type"] == "baseline"]
    mon_rows = samples[samples["type"] == "monitoring"]
    if bl_rows.empty or mon_rows.empty:
        return
    latest_bl = bl_rows["date"].dropna().max()
    if pd.notna(latest_bl):
        for row in mon_rows[mon_rows["date"] < latest_bl].itertuples(index=False):
            flag(row.sample_id, CRITICAL, "monitoring_before_baseline",
                 f"Monitoring date {row.date.date()} precedes "
                 f"latest baseline {latest_bl.date()}")


def check_spatial_outliers(samples, flag):
    """
    Required check 4: treatment monitoring sample more than 500 m from the
    nearest treatment baseline. Marked as CRITICAL.
    """
    no_zero_gps = ~(
        (samples["lat"].astype(float) == 0) & (samples["lon"].astype(float) == 0)
    )
    valid_bl = samples[
        (samples["type"] == "baseline") &
        (samples["plot_type"] == "treatment") &
        no_zero_gps
    ]
    trt_mon = samples[
        (samples["type"] == "monitoring") &
        (samples["plot_type"] == "treatment") &
        no_zero_gps
    ]
    if valid_bl.empty:
        return

    bl_coords = valid_bl[["lat", "lon"]].astype(float).values
    for row in trt_mon.itertuples(index=False):
        min_dist = min(
            haversine_m(float(row.lat), float(row.lon), blat, blon)
            for blat, blon in bl_coords
        )
        if min_dist > SPATIAL_OUTLIER_M:
            flag(row.sample_id, CRITICAL, "spatial_outlier",
                 f"Nearest treatment baseline is {min_dist:,.0f} m away "
                 f"(threshold: {SPATIAL_OUTLIER_M} m)")


def check_tracer_stability(merged, flag):
    """
    Required check 5: Ti deviation >20% from the plot-type group mean.
    Marked as CRITICAL — Ti is the immobile tracer and the denominator in the CDR
    formula. 
    """
    for plot_type in ("treatment", "control"):
        group = merged[(merged["plot_type"] == plot_type) & merged["Ti_ppm"].notna()]
        if group.empty:
            continue
        mean_ti = group["Ti_ppm"].mean()
        for row in group.itertuples(index=False):
            dev = abs(row.Ti_ppm - mean_ti) / mean_ti
            if dev > TI_DEVIATION_PCT:
                flag(row.sample_id, CRITICAL, "tracer_instability",
                     f"Ti = {row.Ti_ppm:,} ppm deviates {dev:.1%} "
                     f"from {plot_type} mean {mean_ti:,.0f} ppm")


def check_lab_status(samples, lab, flag):
    """
    Required check 6: lab status = 'flagged'.
    Marked as CRITICAL — the lab has indicated the measurement is unreliable.
    """
    for row in lab.itertuples(index=False):
        if str(row.status).lower() == "flagged":
            sid = sample_id_for_barcode(row.barcode, samples)
            flag(sid, CRITICAL, "flagged_lab_status",
                 f"Lab result {row.barcode} has status='flagged'")


# ── Bonus checks ──────────────────────────────────────────────────────────────

def check_duplicate_barcodes(samples, flag):
    """
    Bonus: two samples sharing a barcode both receive the same lab result.
    """
    with_barcode = samples[samples["barcode"] != ""]
    duplicated   = with_barcode[with_barcode["barcode"].duplicated(keep=False)]
    for bc, grp in duplicated.groupby("barcode"):
        ids = ", ".join(grp["sample_id"].tolist())
        for sid in grp["sample_id"]:
            flag(sid, CRITICAL, "duplicate_barcode", f"Barcode {bc} shared by {ids}")


def check_duplicate_sample_ids(samples, flag):
    """
    Bonus: duplicate IDs cause the pairing lookup to silently pick the wrong row.
    """
    duplicated = samples[samples["sample_id"].duplicated(keep=False)]
    for sid, grp in duplicated.groupby("sample_id"):
        dates = ", ".join(str(d) for d in grp["date"])
        flag(sid, CRITICAL, "duplicate_sample_id",
             f"sample_id '{sid}' appears {len(grp)} times (dates: {dates})")


def check_element_ranges(samples, lab, flag):
    """
    Bonus: element values outside expected soil ranges.
    Marked as WARNING — values could be real, a unit error, or a decimal mistake.
    CDR will run but results may be inflated; flagged for human review.

    Negative concentrations are physically impossible and always CRITICAL.
    status='complete' with NaN values is also always CRITICAL.
    """
    for elem, (lo, hi) in ELEMENT_RANGES.items():
        if elem not in lab.columns:
            continue
        for row in lab[(lab[elem] < lo) | (lab[elem] > hi)].itertuples(index=False):
            sid = sample_id_for_barcode(row.barcode, samples)
            flag(sid, WARNING, "extreme_element_value",
                 f"{elem} = {getattr(row, elem):,.0f} ppm outside "
                 f"expected range [{lo:,}–{hi:,}]")

    for elem in ("Ca_ppm", "Mg_ppm", "Ti_ppm", "Si_ppm", "Zr_ppm"):
        if elem not in lab.columns:
            continue
        for row in lab[lab[elem] < 0].itertuples(index=False):
            sid = sample_id_for_barcode(row.barcode, samples)
            flag(sid, CRITICAL, "negative_element_value",
                 f"{elem} = {getattr(row, elem):.2f} ppm — physically impossible")

    key_elems = [c for c in ("Ti_ppm", "Ca_ppm", "Mg_ppm") if c in lab.columns]
    for row in lab.itertuples(index=False):
        if str(row.status).lower() == "complete":
            for elem in key_elems:
                if pd.isna(getattr(row, elem)):
                    sid = sample_id_for_barcode(row.barcode, samples)
                    flag(sid, CRITICAL, "status_value_mismatch",
                         f"status='complete' but {elem} is NaN")
                    break


def check_zr_ti_ratio(samples, lab, flag):
    """
    Bonus: Zr/Ti ratio outlier (>3σ from fleet mean).
    Marked as WARNING.
    """
    if "Zr_ppm" not in lab.columns:
        return
    lc = lab.copy()
    lc["zr_ti"] = lc["Zr_ppm"] / lc["Ti_ppm"]
    mean_r = lc["zr_ti"].mean()
    std_r  = lc["zr_ti"].std()
    if std_r == 0:
        return
    for row in lc.itertuples(index=False):
        z = abs(row.zr_ti - mean_r) / std_r
        if z > ZR_TI_ZSCORE_THRESH:
            sid = sample_id_for_barcode(row.barcode, samples)
            flag(sid, WARNING, "zr_ti_ratio_outlier",
                 f"Zr/Ti = {row.zr_ti:.4f} is {z:.1f}σ from fleet mean {mean_r:.4f}")


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_checks(samples, lab):
    """
    Run all checks. Returns list of (identifier, severity, code, message).
    """
    issues = []

    def flag(identifier, severity, code, msg):
        issues.append((identifier, severity, code, msg))

    merged = samples.merge(lab, on="barcode", how="left")

    # Required checks (assignment spec) — all CRITICAL
    check_required_fields(samples, flag)
    check_orphan_records(samples, lab, flag)
    check_baseline_timing(samples, flag)
    check_spatial_outliers(samples, flag)
    check_tracer_stability(merged, flag)
    check_lab_status(samples, lab, flag)

    # Bonus checks
    check_duplicate_barcodes(samples, flag)
    check_duplicate_sample_ids(samples, flag)
    check_element_ranges(samples, lab, flag)
    check_zr_ti_ratio(samples, lab, flag)

    return issues


# ── Output ────────────────────────────────────────────────────────────────────

def print_report(issues):
    critical = [(i, c, m) for i, s, c, m in issues if s == CRITICAL]
    warnings = [(i, c, m) for i, s, c, m in issues if s == WARNING]

    if critical:
        print(f"\n--- CRITICAL ({len(critical)} — excluded from CDR pipeline) ---")
        for identifier, code, msg in critical:
            print(f"ISSUE  {identifier:<22}  {code:<28}  {msg}")

    if warnings:
        print(f"\n--- WARNING ({len(warnings)} — suspicious, kept in pipeline) ---")
        for identifier, code, msg in warnings:
            print(f"ISSUE  {identifier:<22}  {code:<28}  {msg}")

    critical_ids = sorted({i for i, s, c, m in issues if s == CRITICAL})
    print(f"\n--- SUMMARY ---")
    print(f"Total issues  : {len(issues)}  "
          f"(critical: {len(critical)}, warnings: {len(warnings)})")
    print(f"Excluded IDs  : {critical_ids}")

    return critical_ids


def main():
    samples, lab = load_data()
    issues = run_checks(samples, lab)
    return print_report(issues)


if __name__ == "__main__":
    main()