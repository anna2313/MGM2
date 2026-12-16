#!/usr/bin/env python
"""Read-back test of the MGM2 decoder on the OTUs that are present in a sample.

For each chosen sample, every present OTU is decoded from the sample's CLS
embedding (nothing is hidden from the model), and the predicted abundance bin is
compared with the actual bin, within the sample.

Each sample is run under two input conventions:
  without  Unmapped is dropped first, then counts are normalized (OTU shares sum to 1).
  with     counts are normalized by the total INCLUDING Unmapped, then the
           Unmapped row is dropped (OTU shares sum to 1 - unmapped fraction).

Unmapped is never a token in either convention, and the fallback file is not used.

Outputs, written to --out:
  per_otu.tsv.gz   one row per sample x OTU x convention, with all predictions
  per_sample.tsv   rank agreement and accuracy per sample x convention
  summary.txt      the numbers printed at the end of the run
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from mgm2 import MGM2, EmbeddingBank, collate_samples, prepare_sample

ROOT = "/cluster/work/grlab/projects/mtorus_modelling"
FLOOR = 1e-4


def transform(relative):
    """MGM2's abundance scale and within-sample bins (same rule as prepare_sample)."""
    relative = np.asarray(relative, dtype=np.float32)
    values = np.clip(np.log10(np.maximum(relative, np.float32(FLOOR))) + 2, -2, 2)
    thresholds = np.quantile(values, [0.2, 0.4, 0.6, 0.8]).astype(np.float32)
    bins = np.searchsorted(thresholds, values, side="left")
    return values.astype(np.float32), bins.astype(np.int64)


def spearman(a, b):
    """Spearman correlation with average ranks for ties; NaN if either side is constant."""
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", default=f"{ROOT}/outputs/gut_human")
    ap.add_argument("--model", default=f"{ROOT}/mgm2_models/models/xlarge")
    ap.add_argument(
        "--bank", default=f"{ROOT}/mgm2_models/embeddings/otus_99_embeddings.h5"
    )
    ap.add_argument("--out", default=f"{ROOT}/outputs/eval_present_otus")
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument(
        "--min-otus",
        type=int,
        default=20,
        help="skip samples with fewer OTUs; bins need enough OTUs",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def say(*parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        lines.append(text)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    say("device:", device, "| model:", args.model)

    # ------------------------------------------------------------------- data
    npz = np.load(os.path.join(args.data, "counts.npz"))
    data, indices, indptr = npz["data"], npz["indices"], npz["indptr"]
    otu_ids = npz["otu_ids"]
    sample_ids = npz["sample_ids"]
    meta = pd.read_csv(
        os.path.join(args.data, "samples.tsv"),
        sep="\t",
        dtype={"technology": str},
        keep_default_na=False,
    )
    if not np.array_equal(meta["sample_id"].to_numpy(), sample_ids):
        raise SystemExit("samples.tsv and counts.npz are not in the same order")

    eligible = np.flatnonzero(
        (meta["n_otus"].to_numpy() >= args.min_otus)
        & (meta["technology"].to_numpy() != "RNAseq")
    )
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(
        eligible, size=min(args.n_samples, len(eligible)), replace=False
    )
    chosen = chosen[
        np.argsort(meta["n_otus"].to_numpy()[chosen], kind="stable")
    ]  # similar lengths per batch
    say(
        "eligible samples:",
        len(eligible),
        "| chosen:",
        len(chosen),
        "| seed:",
        args.seed,
    )

    # ------------------------------------------------------------------ model
    model = MGM2.from_pretrained(args.model, device=device)
    bank = EmbeddingBank(args.bank)  # no fallback file: an unknown id raises an error

    otu_rows, sample_rows = [], []
    for start in range(0, len(chosen), args.batch_size):
        rows = chosen[start : start + args.batch_size]
        prepared = {"without": [], "with": []}
        counts_kept = []
        for i in rows:
            s, e = indptr[i], indptr[i + 1]
            ids, counts = otu_ids[indices[s:e]], data[s:e].astype(np.float64)
            base = prepare_sample(
                ids, counts, bank
            )  # drops nothing but zeros; top 768; shares sum to 1
            count_of = dict(zip(ids.tolist(), counts.tolist()))
            kept = np.array([count_of[f] for f in base["feature_ids"]])
            total_with_unmapped = float(meta["total_count"].iloc[i])
            alt = dict(base)
            alt["abundance_values"], alt["bins"] = transform(kept / total_with_unmapped)
            prepared["without"].append(base)
            prepared["with"].append(alt)
            counts_kept.append(kept)

        for convention, samples in prepared.items():
            batch = collate_samples(samples, device=device)
            batch["selected"] = (batch["input_ids"] >= 0) & batch[
                "attention_mask"
            ].bool()
            with torch.inference_mode():
                logits, regression = model(batch)["cls_reconstruction"]
            selected = batch["selected"]
            which = selected.nonzero(as_tuple=True)[0].cpu().numpy()
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            regression = regression.float().cpu().numpy()
            true_bin = batch["bins"][selected].cpu().numpy()
            true_value = batch["abundance_values"][selected].cpu().numpy()
            pred_bin = probs.argmax(1)
            expected_bin = probs @ np.arange(5)

            for k, i in enumerate(rows):
                m = which == k
                sample = samples[k]
                if int(m.sum()) != len(sample["feature_ids"]):
                    raise SystemExit(
                        "decoder output does not line up with the sample's OTUs"
                    )
                frame = pd.DataFrame(
                    {
                        "sample_id": sample_ids[i],
                        "convention": convention,
                        "otu_id": sample["feature_ids"],
                        "count": counts_kept[k],
                        "true_value": true_value[m],
                        "true_bin": true_bin[m],
                        "pred_bin": pred_bin[m],
                        "expected_bin": expected_bin[m],
                        "pred_value": regression[m],
                    }
                )
                for b in range(5):
                    frame[f"p{b}"] = probs[m, b]
                otu_rows.append(frame)
                sample_rows.append(
                    {
                        "sample_id": sample_ids[i],
                        "convention": convention,
                        "project": meta["project"].iloc[i],
                        "technology": meta["technology"].iloc[i],
                        "is_infant": meta["is_infant"].iloc[i],
                        "unmapped_fraction": meta["unmapped_fraction"].iloc[i],
                        "n_otus_decoded": int(m.sum()),
                        "n_true_bins": int(len(np.unique(true_bin[m]))),
                        "rank_bins": spearman(pred_bin[m], true_bin[m]),
                        "rank_fine": spearman(expected_bin[m], true_value[m]),
                        "accuracy": float((pred_bin[m] == true_bin[m]).mean()),
                        "within_one_bin": float(
                            (np.abs(pred_bin[m] - true_bin[m]) <= 1).mean()
                        ),
                    }
                )
        say(
            f"  samples {start + len(rows):>5} of {len(chosen)} | {time.time() - t0:.0f}s"
        )

    per_otu = pd.concat(otu_rows, ignore_index=True)
    per_sample = pd.DataFrame(sample_rows)
    per_otu.to_csv(
        os.path.join(args.out, "per_otu.tsv.gz"),
        sep="\t",
        index=False,
        float_format="%.5g",
    )
    per_sample.to_csv(
        os.path.join(args.out, "per_sample.tsv"),
        sep="\t",
        index=False,
        float_format="%.5g",
    )

    # ---------------------------------------------------------------- summary
    def quartiles(x):
        x = np.asarray(x, dtype=float)
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return "no values"
        q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
        return "5%={:.2f} 25%={:.2f} median={:.2f} 75%={:.2f} 95%={:.2f}".format(*q)

    for convention in ["without", "with"]:
        ps = per_sample[per_sample["convention"] == convention]
        po = per_otu[per_otu["convention"] == convention]
        say()
        say(f"== convention: {convention} Unmapped in the total ==")
        say("samples:", len(ps), "| OTU predictions:", len(po))
        say("per-sample rank agreement, predicted bin vs actual bin (Spearman):")
        say(
            "   ",
            quartiles(ps["rank_bins"]),
            "| undefined in",
            int(ps["rank_bins"].isna().sum()),
            "samples",
        )
        say("per-sample rank agreement, expected bin vs actual abundance (Spearman):")
        say("   ", quartiles(ps["rank_fine"]))
        say("per-sample exact bin accuracy (chance is about 0.20):")
        say("   ", quartiles(ps["accuracy"]))
        say("per-sample share within one bin:")
        say("   ", quartiles(ps["within_one_bin"]))
        say(
            "actual bins present per sample:",
            ps["n_true_bins"].value_counts().sort_index().to_dict(),
        )
        table = pd.crosstab(po["true_bin"], po["pred_bin"]).reindex(
            index=range(5), columns=range(5), fill_value=0
        )
        say("confusion matrix, counts (rows = actual bin, columns = predicted bin):")
        say(table.to_string())
        say("confusion matrix, each row as fractions:")
        say(table.div(table.sum(axis=1).clip(lower=1), axis=0).round(3).to_string())

    say()
    say(f"done in {time.time() - t0:.0f}s; files in {args.out}")
    with open(os.path.join(args.out, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
