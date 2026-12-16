#!/usr/bin/env python
"""Step 2: how well does the decoder's abundance VALUE match, for the top bin?

Works from the predictions saved by eval_present_otus.py (per_otu.tsv.gz and
per_sample.tsv). The model is not run again.

All errors are on MGM2's abundance scale: value = log10(relative abundance) + 2,
clipped to [-2, 2]. An error of 0.3 is a factor of 2 in relative abundance; an
error of 1.0 is a factor of 10. error = predicted - actual.

The decoder's value output was only trained on the two highest bins (3 and 4).

Outputs, written to --out:
  per_sample_top_bin.tsv   error and rank agreement per sample x convention
  summary.txt              the numbers printed at the end of the run
"""

import argparse
import os

import numpy as np
import pandas as pd

ROOT = "/cluster/work/grlab/projects/mtorus_modelling"


def rank_corr(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if len(ra) < 3 or ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def metrics(df):
    """Error statistics for a set of OTU predictions."""
    if len(df) == 0:
        return dict(n=0)
    true, pred = df["true_value"].to_numpy(float), df["pred_value"].to_numpy(float)
    err = pred - true
    mse = float(np.mean(err**2))
    var = float(np.var(true))
    return dict(
        n=len(df),
        mean_actual=float(true.mean()),
        mean_predicted=float(pred.mean()),
        bias=float(err.mean()),
        mse=mse,
        rmse=float(np.sqrt(mse)),
        mae=float(np.mean(np.abs(err))),
        median_abs_err=float(np.median(np.abs(err))),
        r2=float(1 - mse / var) if var > 0 else np.nan,
        pearson=pearson(pred, true),
        spearman=rank_corr(pred, true),
    )


def table(rows, index_name):
    frame = pd.DataFrame(rows).set_index(index_name)
    if "n" in frame:
        frame["n"] = frame["n"].astype(int)
    return frame.round(3).to_string()


def quartiles(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "no values"
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return "5%={:.3f} 25%={:.3f} median={:.3f} 75%={:.3f} 95%={:.3f}".format(*q)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pred", default=f"{ROOT}/outputs/eval_present_otus")
    ap.add_argument("--out", default=f"{ROOT}/outputs/eval_top_bin")
    ap.add_argument(
        "--bin",
        type=int,
        default=4,
        help="the bin to study in detail (4 is the top bin)",
    )
    ap.add_argument(
        "--min-otus",
        type=int,
        default=5,
        help="per-sample statistics need at least this many OTUs in the bin",
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    lines = []

    def say(*parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        lines.append(text)

    per_otu = pd.read_csv(os.path.join(args.pred, "per_otu.tsv.gz"), sep="\t")
    per_sample = pd.read_csv(
        os.path.join(args.pred, "per_sample.tsv"),
        sep="\t",
        keep_default_na=False,
        dtype={"technology": str},
    )
    per_sample["unmapped_fraction"] = per_sample["unmapped_fraction"].astype(float)
    info = per_sample[["sample_id", "convention", "technology", "unmapped_fraction"]]
    per_otu = per_otu.merge(info, on=["sample_id", "convention"], how="left")
    per_otu["technology"] = per_otu["technology"].replace("", "(blank)")

    say(
        "predictions read:",
        len(per_otu),
        "rows |",
        per_otu["sample_id"].nunique(),
        "samples",
    )
    say(
        "scale: value = log10(relative abundance) + 2; error 0.3 = factor 2, error 1.0 = factor 10"
    )

    sample_rows = []
    for convention in ["without", "with"]:
        po = per_otu[per_otu["convention"] == convention]
        top = po[po["true_bin"] == args.bin]
        say()
        say(f"== convention: {convention} Unmapped in the total ==")

        # 1. every bin, for context: the value output was trained on bins 3 and 4 only
        say()
        say("1. by actual bin (value output trained on bins 3 and 4 only)")
        rows = [
            dict(actual_bin=b, **metrics(po[po["true_bin"] == b])) for b in range(5)
        ]
        rows.append(dict(actual_bin="3+4", **metrics(po[po["true_bin"] >= 3])))
        say(table(rows, "actual_bin"))

        # 2. the chosen bin, pooled over all samples
        m = metrics(top)
        say()
        say(f"2. bin {args.bin}, all OTUs pooled")
        if m["n"] == 0:
            say("   no OTUs in this bin")
            continue
        say(f"   OTUs: {m['n']}")
        say(
            f"   MSE: {m['mse']:.3f} | RMSE: {m['rmse']:.3f} | mean absolute error: {m['mae']:.3f}"
        )
        say(f"   bias (predicted - actual): {m['bias']:+.3f}")
        say(
            f"   typical error as a factor in relative abundance: x{10 ** m['median_abs_err']:.2f} (median)"
        )
        say(
            f"   MSE if we always predicted the average value of this bin: {np.var(top['true_value']):.3f}"
        )
        say(
            f"   R2: {m['r2']:.3f} | Pearson: {m['pearson']:.3f} | Spearman: {m['spearman']:.3f}"
        )

        # 3. per sample
        for sid, group in top.groupby("sample_id", sort=False):
            if len(group) < args.min_otus:
                continue
            g = metrics(group)
            sample_rows.append(
                dict(
                    sample_id=sid,
                    convention=convention,
                    technology=group["technology"].iloc[0],
                    unmapped_fraction=group["unmapped_fraction"].iloc[0],
                    n_otus_in_bin=g["n"],
                    mse=g["mse"],
                    bias=g["bias"],
                    spearman=g["spearman"],
                )
            )
        ps = pd.DataFrame([r for r in sample_rows if r["convention"] == convention])
        say()
        say(
            f"3. bin {args.bin}, per sample (samples with at least {args.min_otus} OTUs in the bin: {len(ps)})"
        )
        if len(ps):
            say("   MSE:                         ", quartiles(ps["mse"]))
            say("   bias:                        ", quartiles(ps["bias"]))
            say("   rank agreement (Spearman):   ", quartiles(ps["spearman"]))
            shift = np.log10(
                np.clip(1 - ps["unmapped_fraction"].to_numpy(float), 1e-6, None)
            )
            say(
                "   correlation of per-sample bias with log10(1 - unmapped fraction):",
                f"{pearson(ps['bias'], shift):.3f}",
            )

        # 4. calibration within the bin
        say()
        say(f"4. bin {args.bin}, by actual value (ten equal-sized groups, low to high)")
        groups = pd.qcut(top["true_value"].rank(method="first"), 10, labels=False)
        rows = []
        for g, part in top.groupby(groups):
            r = metrics(part)
            rows.append(
                dict(
                    group=int(g) + 1,
                    n=r["n"],
                    mean_actual=r["mean_actual"],
                    mean_predicted=r["mean_predicted"],
                    bias=r["bias"],
                    mse=r["mse"],
                )
            )
        say(table(rows, "group"))

        # 5. by technology
        say()
        say(f"5. bin {args.bin}, by technology")
        rows = []
        for tech, part in top.groupby("technology"):
            r = metrics(part)
            rows.append(
                dict(
                    technology=tech,
                    n=r["n"],
                    bias=r["bias"],
                    mse=r["mse"],
                    mae=r["mae"],
                    pearson=r["pearson"],
                    spearman=r["spearman"],
                )
            )
        say(table(rows, "technology"))

    pd.DataFrame(sample_rows).to_csv(
        os.path.join(args.out, "per_sample_top_bin.tsv"),
        sep="\t",
        index=False,
        float_format="%.5g",
    )
    say()
    say("files in", args.out)
    with open(os.path.join(args.out, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
