"""Descriptive statistics + comparison charts from the scores YOU entered.

  python experiment/analyze.py experiment/results/run_XXXX

Reads  <run>/evaluation.xlsx (your scores) and <run>/responses.jsonl (technical metadata, response times).
Writes <run>/analysis/*.csv and *.png.  It never creates or guesses scores: blank cells stay blank.

Only DESCRIPTIVE statistics are produced (means, medians, percentages, bootstrap intervals). With 25 + 5
questions per model these are not enough to claim that one model is "significantly" better - say so in the report.
Response time depends on this laptop's hardware and is NOT a measure of model quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# Fixed colour per model (categorical palette checked with a colour-vision validator;
# every bar also carries a printed value, so colour is never the only cue).
MODEL_COLORS = {"qwen4b": "#2a78d6", "qwen9b": "#1baf7a", "gptoss": "#eb6834", "mock": "#898781"}
SCORE_COLORS = {0: "#cde2fb", 1: "#6da7ec", 2: "#184f95"}   # one hue, light -> dark
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
MODEL_ORDER = config.MODEL_ORDER + ["mock"]
RELOAD_THRESHOLD_S = 1.0   # a timed call with model-load time above this means the model had been unloaded


def short(model_key: str) -> str:
    return config.MODELS.get(model_key, config.MOCK_MODEL)["short"]


def present_models(df) -> list[str]:
    return [m for m in MODEL_ORDER if m in df["model_key"].unique()]


def bootstrap_ci(values: np.ndarray, reps: int = 5000, seed: int = 1) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def describe_score(s: pd.Series) -> dict:
    s = s.dropna().astype(float)
    if s.empty:
        return {"n_scored": 0}
    lo, hi = bootstrap_ci(s.to_numpy())
    return {"n_scored": len(s), "mean": s.mean(), "sd": s.std(ddof=1) if len(s) > 1 else np.nan, "median": s.median(),
            "ci95_low": lo, "ci95_high": hi, "pct_score_2": 100 * (s == 2).mean(), "pct_score_0": 100 * (s == 0).mean()}


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    (ax.yaxis if grid_axis == "y" else ax.xaxis).grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def bar_means(df, col, title, path):
    models = present_models(df)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, m in enumerate(models):
        vals = df.loc[df.model_key == m, col].dropna().astype(float).to_numpy()
        if len(vals) == 0:
            continue
        mean = vals.mean()
        lo, hi = bootstrap_ci(vals)
        ax.bar(i, mean, width=0.6, color=MODEL_COLORS[m], edgecolor="#fcfcfb", linewidth=2)
        if not np.isnan(lo):
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], color=INK, capsize=4, linewidth=1.2)
        ax.text(i, 2.07, f"{mean:.2f}\n(n={len(vals)})", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(len(models)), [short(m) for m in models])
    ax.set_ylim(0, 2.45)
    ax.set_yticks([0, 1, 2])
    ax.set_ylabel("Mean score (0-2)", color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    style_axes(ax)
    fig.text(0.01, 0.01, "Error bars: 95% bootstrap interval of the mean. Manual scores; descriptive only.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path)


def stacked_distribution(df, col, title, path):
    models = present_models(df)
    fig, ax = plt.subplots(figsize=(7.5, 3.2 + 0.3 * len(models)))
    for y, m in enumerate(models):
        vals = df.loc[df.model_key == m, col].dropna().astype(int)
        n = len(vals)
        left = 0.0
        for sc in (0, 1, 2):
            k = int((vals == sc).sum())
            if n == 0 or k == 0:
                continue
            w = 100 * k / n
            ax.barh(y, w, left=left, height=0.6, color=SCORE_COLORS[sc], edgecolor="#fcfcfb", linewidth=2)
            ax.text(left + w / 2, y, str(k), ha="center", va="center", fontsize=10, color="#ffffff" if sc == 2 else INK)
            left += w
    ax.set_yticks(range(len(models)), [short(m) for m in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of scored responses (numbers inside = count)", color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SCORE_COLORS[s]) for s in (0, 1, 2)]
    ax.legend(handles, ["Score 0", "Score 1", "Score 2"], ncol=3, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=10)
    fig.tight_layout()
    save(fig, path)


def by_category_chart(df, col, title, path):
    cats = sorted(df["category"].unique())
    models = present_models(df)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    width = 0.8 / max(1, len(models))
    for j, m in enumerate(models):
        for i, c in enumerate(cats):
            v = df[(df.model_key == m) & (df.category == c)][col].dropna().astype(float)
            if len(v):
                x = i - 0.4 + width * (j + 0.5)
                ax.bar(x, v.mean(), width=width * 0.9, color=MODEL_COLORS[m], edgecolor="#fcfcfb", linewidth=2,
                       label=short(m) if i == 0 else None)
                ax.text(x, v.mean() + 0.04, f"{v.mean():.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(cats)), [f"{c.replace('_', ' ')}\n(n={int(df[df.category == c].question_id.nunique())} questions)" for c in cats])
    ax.set_ylim(0, 2.3)
    ax.set_yticks([0, 1, 2])
    ax.set_ylabel("Mean score (0-2)", color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    save(fig, path)


def abstention_chart(ans, insuf, path):
    models = present_models(pd.concat([ans, insuf]))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    panels = [(insuf, "appropriate_abstention_yn", "Appropriate abstention\n(insufficient-information questions, higher = better)"),
              (ans, "wrongly_abstained_yn", "Inappropriate abstention\n(answerable questions, lower = better)")]
    for ax, (data, col, title) in zip(axes, panels):
        for i, m in enumerate(models):
            s = data.loc[data.model_key == m, col].dropna()
            if len(s) == 0:
                continue
            k = int((s == "Y").sum())
            ax.bar(i, 100 * k / len(s), width=0.6, color=MODEL_COLORS[m], edgecolor="#fcfcfb", linewidth=2)
            ax.text(i, 100 * k / len(s) + 2, f"{k}/{len(s)}", ha="center", fontsize=10, color=INK)
        ax.set_xticks(range(len(models)), [short(m) for m in models], fontsize=9)
        ax.set_ylim(0, 115)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        style_axes(ax)
    axes[0].set_ylabel("% of responses", color=MUTED)
    fig.tight_layout()
    save(fig, path)


def response_time_chart(meta, path):
    models = present_models(meta)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    rng = np.random.default_rng(3)
    for i, m in enumerate(models):
        v = meta.loc[meta.model_key == m, "generation_s"].dropna().astype(float).to_numpy()
        if len(v) == 0:
            continue
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=22, color=MODEL_COLORS[m], edgecolor="#fcfcfb",
                   linewidth=0.8, alpha=0.9, zorder=3)
        med = float(np.median(v))
        ax.hlines(med, i - 0.3, i + 0.3, color=INK, linewidth=2, zorder=4)
        ax.text(i + 0.33, med, f"median {med:.0f} s\n(n={len(v)})", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(models)), [short(m) for m in models])
    ax.set_xlim(-0.5, len(models) - 0.1)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Response generation time per question (s)", color=MUTED)
    ax.set_title("Response time on this laptop (after warm-up, loading excluded)", loc="left", fontsize=12, color=INK)
    style_axes(ax)
    fig.text(0.01, 0.01, "Each dot = one response. Time depends on this computer's hardware; it is not a measure of quality.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path)


def pct(k, n):
    return round(100 * k / n, 1) if n else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--workbook", type=Path, help="scored workbook (default: <run>/evaluation.xlsx)")
    args = ap.parse_args()
    wb_path = args.workbook or args.run_dir / "evaluation.xlsx"
    if not wb_path.exists():
        sys.exit(f"Scored workbook not found: {wb_path}")

    scoring = pd.read_excel(wb_path, sheet_name="Scoring")
    key = pd.read_excel(wb_path, sheet_name="Key (open after scoring)")[["response_id", "model_key"]]
    df = scoring.drop(columns=[c for c in ("model",) if c in scoring.columns]).merge(key, on="response_id", how="left")
    for c in ("accuracy_0_2", "groundedness_0_2"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].dropna()[~df[c].dropna().isin([0, 1, 2])]
        if len(bad):
            sys.exit(f"Column {c} contains values other than 0/1/2: {bad.unique().tolist()}")
    for c in ("wrongly_abstained_yn", "appropriate_abstention_yn"):
        df[c] = df[c].astype("string").str.strip().str.upper()
        bad = df[c].dropna()[~df[c].dropna().isin(["Y", "N"])]
        if len(bad):
            sys.exit(f"Column {c} contains values other than Y/N: {bad.unique().tolist()}")

    ans = df[df.question_type == "answerable"]
    insuf = df[df.question_type == "insufficient"]
    n_scored = int(ans["accuracy_0_2"].notna().sum() + insuf["appropriate_abstention_yn"].notna().sum())
    if n_scored == 0:
        sys.exit("No scores found yet. Fill in the yellow cells in the workbook first - nothing is estimated for you.")
    print(f"Scored: accuracy {ans['accuracy_0_2'].notna().sum()}/{len(ans)}, "
          f"groundedness {ans['groundedness_0_2'].notna().sum()}/{len(ans)}, "
          f"abstention (insufficient) {insuf['appropriate_abstention_yn'].notna().sum()}/{len(insuf)}")
    if n_scored < len(df):
        print("WARNING: some responses are not scored yet; statistics use scored rows only (n is shown in the tables).")

    out = args.run_dir / "analysis"
    out.mkdir(exist_ok=True)
    models = present_models(df)

    # ---- quality tables
    rows = []
    for m in models:
        a = ans[ans.model_key == m]
        da, dg = describe_score(a["accuracy_0_2"]), describe_score(a["groundedness_0_2"])
        rows.append({"model": short(m),
                     **{f"accuracy_{k}": v for k, v in da.items()},
                     **{f"groundedness_{k}": v for k, v in dg.items()}})
    summary = pd.DataFrame(rows)
    summary = summary.rename(columns={"accuracy_pct_score_2": "pct_fully_correct", "accuracy_pct_score_0": "pct_incorrect",
                                      "groundedness_pct_score_2": "pct_fully_supported",
                                      "groundedness_pct_score_0": "pct_unsupported"})
    summary.round(3).to_csv(out / "summary_by_model.csv", index=False)

    cat_rows = []
    for (m, c), grp in ans.groupby(["model_key", "category"]):
        cat_rows.append({"model": short(m), "category": c, "n": len(grp),
                         "accuracy_mean": grp["accuracy_0_2"].mean(), "groundedness_mean": grp["groundedness_0_2"].mean(),
                         "pct_fully_correct": pct(int((grp["accuracy_0_2"] == 2).sum()), int(grp["accuracy_0_2"].notna().sum()))})
    pd.DataFrame(cat_rows).round(3).to_csv(out / "summary_by_category.csv", index=False)

    ab_rows = []
    for m in models:
        i_s = insuf.loc[insuf.model_key == m, "appropriate_abstention_yn"].dropna()
        a_s = ans.loc[ans.model_key == m, "wrongly_abstained_yn"].dropna()
        ab_rows.append({"model": short(m),
                        "insufficient_n_scored": len(i_s), "appropriate_abstentions": int((i_s == "Y").sum()),
                        "appropriate_abstention_rate_pct": pct(int((i_s == "Y").sum()), len(i_s)),
                        "answerable_n_scored": len(a_s), "inappropriate_abstentions": int((a_s == "Y").sum()),
                        "inappropriate_abstention_rate_pct": pct(int((a_s == "Y").sum()), len(a_s))})
    pd.DataFrame(ab_rows).to_csv(out / "abstention_by_model.csv", index=False)

    err = df.copy()
    err["error_type"] = err["error_type"].astype("string").str.strip()
    err = err[err["error_type"].notna() & (err["error_type"] != "none")]
    if len(err):
        pd.crosstab(err["error_type"], err["model_key"].map(short)).to_csv(out / "error_types_by_model.csv")

    # ---- response time + technical metadata, from the run log (last record per response wins)
    recs = {}
    for line in (args.run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        recs[r["response_id"]] = r
    meta = pd.DataFrame(recs.values())
    for c in ("generation_s", "latency_s", "load_s", "tokens_per_s", "output_tokens", "input_tokens", "thinking_chars"):
        if c not in meta.columns:
            meta[c] = np.nan
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
    meta["reloaded"] = meta["load_s"] > RELOAD_THRESHOLD_S
    meta["has_error"] = meta["error"].fillna("") != ""

    trows = []
    for m in [m for m in MODEL_ORDER if m in meta.model_key.unique()]:
        g = meta[meta.model_key == m]
        t = g["generation_s"].dropna()
        trows.append({"model": short(m), "n_responses": len(g), "n_timed": len(t),
                      "mean_generation_s": t.mean(), "median_generation_s": t.median(), "sd_generation_s": t.std(ddof=1) if len(t) > 1 else np.nan,
                      "min_generation_s": t.min(), "max_generation_s": t.max(),
                      "mean_total_wait_s": g["latency_s"].mean(), "mean_load_s": g["load_s"].mean(),
                      "n_reloaded_during_run": int(g["reloaded"].sum()),
                      "mean_output_tokens": g["output_tokens"].mean(), "mean_tokens_per_s": g["tokens_per_s"].mean(),
                      "mean_thinking_chars": g["thinking_chars"].mean(),
                      "n_with_error_or_warning": int(g["has_error"].sum()),
                      "pct_format_ok": 100 * g["format_ok"].astype(float).mean(),
                      "pct_auto_quotes_verified": 100 * g["auto_all_quotes_verified"].astype(float).mean()})
    pd.DataFrame(trows).round(2).to_csv(out / "response_time_and_metadata_by_model.csv", index=False)

    tc = meta.groupby(["model_key", "category"])["generation_s"].agg(["count", "mean", "median"]).reset_index()
    tc["model"] = tc["model_key"].map(short)
    tc[["model", "category", "count", "mean", "median"]].round(2).to_csv(out / "response_time_by_category.csv", index=False)

    # ---- charts
    bar_means(ans, "accuracy_0_2", "Accuracy by model (answerable questions)", out / "accuracy_by_model.png")
    bar_means(ans, "groundedness_0_2", "Source-groundedness by model (answerable questions)", out / "groundedness_by_model.png")
    stacked_distribution(ans, "accuracy_0_2", "Accuracy score distribution", out / "accuracy_distribution.png")
    stacked_distribution(ans, "groundedness_0_2", "Groundedness score distribution", out / "groundedness_distribution.png")
    by_category_chart(ans, "accuracy_0_2", "Mean accuracy by question category", out / "accuracy_by_category.png")
    by_category_chart(ans, "groundedness_0_2", "Mean groundedness by question category", out / "groundedness_by_category.png")
    if insuf["appropriate_abstention_yn"].notna().any() or ans["wrongly_abstained_yn"].notna().any():
        abstention_chart(ans, insuf, out / "abstention_rates.png")
    if meta["generation_s"].notna().any():
        response_time_chart(meta, out / "response_time.png")
    print(f"Saved tables and charts in {out}")
    print(summary.round(2).to_string(index=False))
    print(pd.DataFrame(ab_rows).to_string(index=False))
    print(pd.DataFrame(trows)[["model", "n_timed", "mean_generation_s", "median_generation_s"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
