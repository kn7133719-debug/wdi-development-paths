#!/usr/bin/env python3
"""Reproducible WDI income/life-expectancy convergence analysis."""
from __future__ import annotations
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
BASE = "https://api.worldbank.org/v2/country/all/indicator"
START_DOWNLOAD, END_DOWNLOAD = 1960, 2025
INDICATORS = {
    "gdp_ppp": "NY.GDP.PCAP.PP.KD",
    "life_expectancy": "SP.DYN.LE00.IN",
}


def _get_pages(url: str) -> list:
    """Fetch all API pages; reject non-JSON/error-shaped responses."""
    rows = []
    page = 1
    total_pages = None
    while total_pages is None or page <= total_pages:
        response = requests.get(url, params={"format": "json", "per_page": 20000, "page": page,
                                             "date": f"{START_DOWNLOAD}:{END_DOWNLOAD}"}, timeout=90)
        response.raise_for_status()
        try:
            body = response.json()
        except ValueError as exc:
            raise RuntimeError(f"World Bank API returned invalid JSON for {url}") from exc
        if not isinstance(body, list) or len(body) != 2 or not isinstance(body[0], dict) or not isinstance(body[1], list):
            raise RuntimeError(f"Unexpected World Bank API response: {str(body)[:400]}")
        meta, data = body
        if meta.get("message"):
            raise RuntimeError(f"World Bank API error: {meta['message']}")
        total_pages = int(meta.get("pages", 1))
        if page == 1 and int(meta.get("total", 0)) == 0:
            raise RuntimeError(f"World Bank API returned no records for {url}")
        rows.extend(data)
        page += 1
    return rows


def download() -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "World Bank World Development Indicators API",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_requested": [START_DOWNLOAD, END_DOWNLOAD],
        "files": {},
    }
    catalog_url = "https://api.worldbank.org/v2/country"
    response = requests.get(catalog_url, params={"format": "json", "per_page": 400}, timeout=90)
    response.raise_for_status()
    catalog_body = response.json()
    if (not isinstance(catalog_body, list) or len(catalog_body) != 2 or
            not isinstance(catalog_body[0], dict) or not isinstance(catalog_body[1], list) or
            int(catalog_body[0].get("total", 0)) == 0):
        raise RuntimeError("Malformed or empty World Bank country catalogue response")
    countries = catalog_body[1]
    if not all(isinstance(c, dict) and {"id", "name", "region"}.issubset(c) for c in countries):
        raise RuntimeError("Unexpected schema in World Bank country catalogue")
    country_path = RAW / "countries.json"
    country_path.write_text(json.dumps(countries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    country_bytes = country_path.read_bytes()
    manifest["files"][country_path.name] = {
        "url": f"{catalog_url}?format=json&per_page=400", "records": len(countries),
        "bytes": len(country_bytes), "sha256": hashlib.sha256(country_bytes).hexdigest(),
    }
    for short, code in INDICATORS.items():
        url = f"{BASE}/{code}"
        records = _get_pages(url)
        if not records or not all(isinstance(r, dict) for r in records):
            raise RuntimeError(f"Malformed or empty record list for {code}")
        needed = {"country", "countryiso3code", "date", "value", "indicator"}
        if not needed.issubset(records[0]):
            raise RuntimeError(f"Missing expected fields for {code}: {sorted(needed - set(records[0]))}")
        for row in records:
            if row["indicator"].get("id") != code:
                raise RuntimeError(f"Unexpected indicator id in {code} response")
            if not re.fullmatch(r"\d{4}", str(row["date"])):
                raise RuntimeError(f"Invalid year in {code} response: {row['date']!r}")
            if row["value"] is not None and not isinstance(row["value"], (int, float)):
                raise RuntimeError(f"Non-numeric value in {code} response")
        path = RAW / f"{short}.json"
        path.write_text(json.dumps(records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        content = path.read_bytes()
        manifest["files"][path.name] = {
            "url": f"{url}?format=json&per_page=20000&date={START_DOWNLOAD}%3A{END_DOWNLOAD}",
            "records": len(records), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
        }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_data() -> tuple[pd.DataFrame, dict]:
    country_path = RAW / "countries.json"
    if not country_path.exists():
        raise FileNotFoundError(f"Missing {country_path}; run with --download")
    country_records = json.loads(country_path.read_text(encoding="utf-8"))
    country_df = pd.json_normalize(country_records)
    if not {"id", "name", "region.id"}.issubset(country_df.columns):
        raise ValueError("Unexpected WDI country catalogue schema")
    country_df = country_df.rename(columns={"id": "iso3", "name": "country_name", "region.id": "region_id"})
    frames = []
    for short, code in INDICATORS.items():
        path = RAW / f"{short}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run with --download")
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            raise ValueError(f"Malformed/empty source file {path}")
        df = pd.json_normalize(records)
        required = {"countryiso3code", "country.value", "country.id", "date", "value", "indicator.id"}
        if not required.issubset(df.columns):
            raise ValueError(f"Unexpected WDI file schema {path}: {sorted(required - set(df.columns))}")
        df = df.rename(columns={"countryiso3code": "iso3", "country.value": "api_country_name",
                                "date": "year", "value": short})
        if not (df["indicator.id"] == code).all():
            raise ValueError(f"Indicator code mismatch in {path}")
        df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
        df[short] = pd.to_numeric(df[short], errors="coerce")
        # Match the current WDI economy catalogue; aggregate API rows (for example AFE) have no ISO3 economy entry.
        df = df.merge(country_df[["iso3", "country_name", "region_id"]], on="iso3", how="inner", validate="many_to_one")
        df = df[(df["region_id"] != "NA") & df["iso3"].astype(str).str.fullmatch(r"[A-Z]{3}")]
        if df.duplicated(["iso3", "year"]).any():
            raise ValueError(f"Duplicate economy-year records in {path}")
        frames.append(df[["iso3", "year", "country_name", "region_id", short]])
    merged = frames[0].merge(frames[1], on=["iso3", "year"], how="outer", suffixes=("_gdp", "_life"), validate="one_to_one")
    merged["country_name"] = merged["country_name_gdp"].combine_first(merged["country_name_life"])
    merged["region_id"] = merged["region_id_gdp"].combine_first(merged["region_id_life"])
    merged = merged.drop(columns=["country_name_gdp", "country_name_life", "region_id_gdp", "region_id_life"])
    merged = merged[(merged.year >= START_DOWNLOAD) & (merged.year <= END_DOWNLOAD)].copy()
    if ((merged.gdp_ppp.dropna() <= 0).any() or (merged.life_expectancy.dropna() <= 0).any()):
        raise ValueError("Expected positive values for log income and life expectancy")
    return merged, {"economies": int(merged.iso3.nunique()), "rows": int(len(merged))}


def select_window(data: pd.DataFrame, min_coverage: float = 0.60, min_economies: int = 70,
                  minimum_years: int = 10) -> tuple[int, int, pd.DataFrame]:
    """Longest uninterrupted span meeting a coverage floor derived from observed countries."""
    d = data[(data.year >= 1990) & (data.year <= END_DOWNLOAD)].copy()
    pair = d.dropna(subset=["gdp_ppp", "life_expectancy"])
    counts = pair.groupby("year").iso3.nunique().reindex(range(1990, END_DOWNLOAD + 1), fill_value=0)
    n_eligible = int(pair.iso3.nunique())
    floor = max(min_economies, math.ceil(min_coverage * n_eligible))
    valid_years = counts[counts >= floor].index.to_list()
    runs = []
    for year in valid_years:
        if not runs or year != runs[-1][-1] + 1:
            runs.append([year])
        else:
            runs[-1].append(year)
    qualifying = [r for r in runs if len(r) >= minimum_years]
    if not qualifying:
        raise RuntimeError(f"No contiguous {minimum_years}-year window meets paired coverage floor {floor}; observed eligible economies={n_eligible}")
    chosen = max(qualifying, key=lambda r: (len(r), r[-1]))
    coverage = counts.rename("paired_economies").rename_axis("year").reset_index()
    return chosen[0], chosen[-1], coverage.assign(coverage_floor=floor)


def _regression(x: np.ndarray, y: np.ndarray, clusters: np.ndarray | None = None) -> dict:
    """OLS with HC3 covariance or one-way cluster-robust sandwich covariance."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n, k = x.shape
    if n <= k + 1:
        raise ValueError("Insufficient observations for regression")
    bread = np.linalg.pinv(x.T @ x)
    beta = bread @ x.T @ y
    resid = y - x @ beta
    if clusters is None:
        # HC3: X' diag((e/(1-h))^2) X; written explicitly for numerical clarity.
        h = np.sum((x @ bread) * x, axis=1)
        meat = x.T @ ((resid / np.maximum(1e-10, 1 - h) ** 1)[:, None] ** 2 * x)
    else:
        meat = np.zeros((k, k))
        groups = np.asarray(clusters)
        unique = np.unique(groups)
        for group in unique:
            idx = groups == group
            score = x[idx].T @ resid[idx]
            meat += np.outer(score, score)
        g = len(unique)
        if g > 1:
            meat *= (g / (g - 1)) * ((n - 1) / (n - k))
    cov = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    z = beta / np.where(se == 0, np.nan, se)
    p = np.array([math.erfc(abs(float(v)) / math.sqrt(2)) if np.isfinite(v) else np.nan for v in z])
    return {"coef": beta, "se": se, "p": p, "n": n, "r2": 1 - float(resid @ resid) / float(((y-y.mean()) @ (y-y.mean()))) if np.var(y) > 0 else float("nan")}


def _fit_convergence(panel: pd.DataFrame, metric: str, start: int, end: int, cluster: bool) -> dict:
    level = np.log(panel[metric]) if metric == "gdp_ppp" else panel[metric].astype(float)
    temp = panel[["iso3", "year"]].copy()
    temp["level"] = level
    prev = temp.rename(columns={"year": "prev_year", "level": "lag"})
    prev["year"] = prev["prev_year"] + 1
    cur = temp.rename(columns={"year": "year", "level": "current"})
    xdf = cur.merge(prev[["iso3", "prev_year", "year", "lag"]], on=["iso3", "year"], how="inner", validate="one_to_one")
    xdf = xdf[(xdf.year > start) & (xdf.year <= end)].copy()
    xdf["change"] = xdf.current - xdf.lag
    years = sorted(xdf.year.unique())
    dummies = np.column_stack([(xdf.year.to_numpy() == yr).astype(float) for yr in years[1:]]) if len(years) > 1 else np.empty((len(xdf), 0))
    design = np.column_stack([np.ones(len(xdf)), xdf.lag.to_numpy(), dummies])
    result = _regression(design, xdf.change.to_numpy(), xdf.iso3.to_numpy() if cluster else None)
    return {"metric": metric, "estimate": float(result["coef"][1]), "std_error": float(result["se"][1]),
            "p_value_normal_approx": float(result["p"][1]), "observations": int(result["n"]),
            "countries": int(xdf.iso3.nunique()), "r_squared": float(result["r2"]),
            "interpretation": "negative estimate is consistent with conditional-on-year-effects beta convergence; not a causal effect"}


def _endpoint_regression(panel: pd.DataFrame, metric: str) -> dict:
    start, end = int(panel.year.min()), int(panel.year.max())
    d = panel[panel.year.isin([start, end])].pivot(index="iso3", columns="year", values=metric).dropna()
    if start not in d.columns or end not in d.columns or start == end:
        raise ValueError("Endpoint window cannot be estimated")
    if metric == "gdp_ppp":
        a, b = np.log(d[start].to_numpy()), np.log(d[end].to_numpy())
    else:
        a, b = d[start].to_numpy(), d[end].to_numpy()
    y = (b-a)/(end-start)
    reg = _regression(np.column_stack([np.ones(len(a)), a]), y)
    return {"metric": metric, "start_year": start, "end_year": end, "years": end-start,
            "estimate": float(reg["coef"][1]), "std_error_hc3": float(reg["se"][1]),
            "p_value_normal_approx": float(reg["p"][1]), "countries": int(len(a)),
            "mean_annual_change": float(y.mean()), "median_annual_change": float(np.median(y)), "r_squared": float(reg["r2"])}


def _year_distribution(panel: pd.DataFrame, start: int, end: int, cohort: set[str] | None = None) -> pd.DataFrame:
    d = panel[(panel.year >= start) & (panel.year <= end)].copy()
    if cohort is not None:
        d = d[d.iso3.isin(cohort)]
    records=[]
    for year, g in d.groupby("year"):
        for metric, transform in [("gdp_ppp", np.log), ("life_expectancy", lambda x: x)]:
            s = transform(g[metric].dropna()).astype(float)
            if s.empty: continue
            records.append({"year":int(year),"metric":metric,"economies":int(s.size),"mean":float(s.mean()),"std_dev":float(s.std(ddof=1)),
                            "p10":float(s.quantile(.10)),"p25":float(s.quantile(.25)),"median":float(s.median()),"p75":float(s.quantile(.75)),"p90":float(s.quantile(.90)),"p90_p10_gap":float(s.quantile(.90)-s.quantile(.10))})
    return pd.DataFrame(records)


def analyze() -> dict:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    data, data_info = load_data()
    start, end, coverage = select_window(data)
    panel = data[data.year.between(start, end)].dropna(subset=["gdp_ppp", "life_expectancy"]).copy()
    coverage.to_csv(OUT / "annual_coverage.csv", index=False)
    distributions = _year_distribution(data, start, end)
    distributions.to_csv(OUT / "distribution_by_year.csv", index=False)
    # Strict balanced cohort supports like-for-like dispersion and the fixed baseline-income terciles.
    observed = panel.pivot(index="iso3", columns="year", values=["gdp_ppp", "life_expectancy"])
    complete = observed.dropna(axis=0, how="any")
    balanced_codes = set(complete.index)
    balanced = panel[panel.iso3.isin(balanced_codes)].copy()
    balanced_dist = _year_distribution(balanced, start, end, balanced_codes)
    balanced_dist.to_csv(OUT / "balanced_distribution_by_year.csv", index=False)
    baseline = panel[panel.year == start][["iso3", "gdp_ppp", "life_expectancy"]].dropna().drop_duplicates("iso3").copy()
    baseline["income_tercile"] = pd.qcut(baseline.gdp_ppp.rank(method="first"), 3, labels=["нижняя треть", "средняя треть", "верхняя треть"])
    baseline["life_tercile"] = pd.qcut(baseline.life_expectancy.rank(method="first"), 3, labels=["нижняя треть", "средняя треть", "верхняя треть"])
    group_members = baseline[["iso3", "income_tercile", "life_tercile"]]
    group_panel = panel.merge(group_members, on="iso3", how="inner", validate="many_to_one")
    group_rows=[]
    for grouping in ["income_tercile", "life_tercile"]:
        for group, g in group_panel.groupby(grouping, observed=True):
            for year, gy in g.groupby("year"):
                for metric, transform in [("gdp_ppp", np.log), ("life_expectancy", lambda x:x)]:
                    val=transform(gy[metric].dropna())
                    if len(val): group_rows.append({"grouping":grouping,"baseline_group":str(group),"year":int(year),"metric":metric,"economies":int(len(val)),"mean":float(val.mean()),"median":float(val.median())})
    group_df=pd.DataFrame(group_rows)
    group_df.to_csv(OUT / "fixed_baseline_groups.csv", index=False)
    # Balanced-cohort annual dispersion distinguishes genuine distribution movement from changing coverage.
    regressions = [_fit_convergence(panel, metric, start, end, True) for metric in INDICATORS]
    endpoint = [_endpoint_regression(panel, metric) for metric in INDICATORS]
    # Repeat endpoint beta estimates over subwindows and on distinct, pre-specified baseline tercile groupings.
    sensitivity=[]
    duration=end-start
    candidate_windows=[("selected", start, end)]
    if duration >= 19: candidate_windows.append(("latest_20_years", end-19, end))
    if duration >= 14: candidate_windows.append(("latest_15_years", end-14, end))
    for name, lo, hi in candidate_windows:
        pp=panel[panel.year.between(lo, hi)]
        for metric in INDICATORS:
            row=_endpoint_regression(pp,metric); row["window_scenario"]=name; row["grouping_sensitivity"]="all paired economies"; sensitivity.append(row)
        for grouping in ["income_tercile","life_tercile"]:
            gp=pp.merge(group_members[["iso3",grouping]],on="iso3",how="inner")
            for group, part in gp.groupby(grouping, observed=True):
                for metric in INDICATORS:
                    row=_endpoint_regression(part,metric); row["window_scenario"]=name; row["grouping_sensitivity"]=f"{grouping}:{group}"; sensitivity.append(row)
    sens=pd.DataFrame(sensitivity)
    sens.to_csv(OUT / "sensitivity.csv",index=False)
    # Compact numerical report, including annualized endpoint shifts in raw interpretable units.
    metric_lookup={r["metric"]:r for r in endpoint}
    annual_changes={"gdp_ppp_mean_log_change_per_year":metric_lookup["gdp_ppp"]["mean_annual_change"],
                    "life_expectancy_mean_years_per_year":metric_lookup["life_expectancy"]["mean_annual_change"]}
    selected_counts=coverage[coverage.year.between(start,end)]
    summary={
        "analysis": "Income and longevity convergence across economies",
        "source": "World Bank World Development Indicators (WDI), API; data retrieved at runtime",
        "indicators": {"gdp_ppp":{"code":INDICATORS["gdp_ppp"],"unit":"constant 2021 international dollars per person","analysis_scale":"natural logarithm"},
                       "life_expectancy":{"code":INDICATORS["life_expectancy"],"unit":"years","analysis_scale":"levels"}},
        "window_selection": {"download_years":[START_DOWNLOAD,END_DOWNLOAD],"analysis_years":[start,end],"selection_rule":"Longest uninterrupted window since 1990 with >=60% of economies observed in both series each year, and at least 70 paired economies; minimum 10 years.","paired_coverage_floor_economies":int(selected_counts.coverage_floor.iloc[0]),"eligible_economies_with_any_pair":int(panel.iso3.nunique())},
        "sample": {"source_rows_after_aggregate_exclusion":data_info["rows"],"economies_in_source":data_info["economies"],"window_country_year_pairs":int(len(panel)),"endpoint_pair_economies":int(panel[panel.year.isin([start,end])].groupby("iso3").year.nunique().eq(2).sum()),"strict_balanced_economies":int(len(balanced_codes)),"annual_paired_coverage_min":int(selected_counts.paired_economies.min()),"annual_paired_coverage_median":float(selected_counts.paired_economies.median()),"annual_paired_coverage_max":int(selected_counts.paired_economies.max())},
        "panel_convergence":regressions,
        "endpoint_convergence":endpoint,
        "average_annual_change":annual_changes,
        "classification_and_geography": "Only three-letter economy codes with a non-NA WDI region are retained; WDI aggregate regions are excluded. Baseline terciles are formed from the observed sample and fixed over each comparison window, not World Bank income classifications. No historical boundary/code harmonization is imposed; country splits, mergers and code changes can interrupt continuity.",
        "methods": {"panel_model":"Annual first difference of log GDP per capita PPP, or life expectancy level, regressed on its one-year lag plus year fixed effects; standard errors clustered by economy. Only adjacent-year pairs are used.","endpoint_model":"Annualized endpoint change regressed on starting level; GDP per capita is in logs. HC3 standard errors.","sigma":"Cross-sectional standard deviation and p90-p10 range by year, both for available paired economies and the strict balanced cohort.","inference":"Two-sided normal approximation for reported robust p-values; descriptive/convergence association only, not causal."},
        "sensitivity_scenarios": sorted(sens.window_scenario.unique().tolist()),
        "license_attribution": "World Bank, World Development Indicators (WDI), https://datacatalog.worldbank.org/search/dataset/0037712/world-development-indicators, CC BY 4.0. This project selects two WDI indicators, excludes aggregate economies, reshapes API records to a country-year panel, calculates derived descriptive statistics/regressions, and visualizes aggregated outputs."
    }
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    _make_plot(group_df,panel,start,end)
    return summary


def _make_plot(group_df: pd.DataFrame, panel: pd.DataFrame, start: int, end: int) -> None:
    fig, axes=plt.subplots(1,2,figsize=(13,5.2),constrained_layout=True)
    colors={"нижняя треть":"#31688e","средняя треть":"#35b779","верхняя треть":"#fde725"}
    labels={"нижняя треть":"Нижняя треть","средняя треть":"Средняя треть","верхняя треть":"Верхняя треть"}
    for ax, metric, title in [(axes[0],"gdp_ppp","Доход по ППС: ln GDP на душу"),(axes[1],"life_expectancy","Продолжительность жизни")]:
        start_values=panel.loc[panel.year.eq(start),metric].dropna().astype(float)
        if metric=="gdp_ppp": start_values=np.log(start_values)
        reference_mean=float(start_values.mean())
        reference_sd=float(start_values.std(ddof=1))
        for group in ["нижняя треть","средняя треть","верхняя треть"]:
            g=group_df[(group_df.grouping=="income_tercile")&(group_df.baseline_group==group)&(group_df.metric==metric)]
            if not g.empty:
                ax.plot(g.year,(g["mean"]-reference_mean)/reference_sd,label=labels[group],color=colors[group],lw=2.2)
        ax.axhline(0,color="#777777",lw=.8,alpha=.6)
        ax.set_title(title,fontsize=13);ax.set_xlabel("Год");ax.set_ylabel(f"Средний z-score относительно {start} года");ax.grid(alpha=.22)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle(f"Траектории стран по исходному уровню дохода, {start}–{end}\nz-score метрик относительно общего распределения {start} года; фиксированные терцили дохода",fontsize=14)
    fig.savefig(FIG/"development_paths.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true",help="Fetch current WDI values through the World Bank API before analysis")
    args=parser.parse_args()
    if args.download:
        manifest=download()
        print("Downloaded:",json.dumps(manifest["files"],ensure_ascii=False))
    result=analyze()
    print(json.dumps({"window":result["window_selection"]["analysis_years"],"sample":result["sample"],"panel_convergence":result["panel_convergence"],"endpoint_convergence":result["endpoint_convergence"]},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
