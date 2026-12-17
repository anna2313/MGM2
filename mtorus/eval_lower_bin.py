#!/usr/bin/env python
"""Step 3: the lowest bin, and whether the decoder can tell present from absent.

For the same 500 samples as step 1 (same seed and rules), the decoder is asked about
  - every OTU that is present in the sample (as in step 1), and
  - OTUs that are ABSENT from the sample, in two kinds:
      absent, common in gut    drawn in proportion to how often the OTU occurs
                               in the gut set (hard cases)
      absent, not seen in gut  OTUs that never occur in the gut set (easy cases)

Absent OTUs are not in the model's input. They are decoded by calling the decoder
directly with the sample's CLS embedding and the OTU's embedding from the bank.

The question: does the decoder answer differently for an absent OTU than for a
present OTU in the lowest bin (bin 0)? If not, the decoder needs a separate,
learned presence/absence part.

AUROC is used to measure separation: 0.5 = cannot tell the two groups apart,
1.0 = perfect. The reference is the OTU's prevalence in the gut set, which
ignores the sample altogether.

Outputs, written to --out:
  per_otu.tsv.gz   one row per sample x OTU x convention (present and absent)
  per_sample.tsv   separation per sample x convention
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
ABSENT_GUT = "absent, common in gut"
ABSENT_OTHER = "absent, not seen in gut"


def transform(relative):
    """MGM2's abundance scale and within-sample bins (same rule as prepare_sample)."""
    relative = np.asarray(relative, dtype=np.float32)
    values = np.clip(np.log10(np.maximum(relative, np.float32(FLOOR))) + 2, -2, 2)
    thresholds = np.quantile(values, [0.2, 0.4, 0.6, 0.8]).astype(np.float32)
    bins = np.searchsorted(thresholds, values, side="left")
    return values.astype(np.float32), bins.astype(np.int64)


def auroc(positive, negative):
    """Probability that a random positive scores above a random negative (ties count half)."""
    positive, negative = np.asarray(positive, dtype=float), np.asarray(
        negative, dtype=float
    )
    if len(positive) == 0 or len(negative) == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([positive, negative])).rank().to_numpy()
    n_pos, n_neg = len(positive), len(negative)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def quartiles(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "no values"
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return "5%={:.2f} 25%={:.2f} median={:.2f} 75%={:.2f} 95%={:.2f}".format(*q)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", default=f"{ROOT}/outputs/gut_human")
    ap.add_argument("--model", default=f"{ROOT}/mgm2_models/models/xlarge")
    ap.add_argument(
        "--bank", default=f"{ROOT}/mgm2_models/embeddings/otus_99_embeddings.h5"
    )
    ap.add_argument("--out", default=f"{ROOT}/outputs/eval_lowest_bin")
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--min-otus", type=int, default=20)
    ap.add_argument(
        "--max-absent",
        type=int,
        default=200,
        help="absent OTUs of each kind per sample, at most",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="keep at 0 to use the same samples as step 1",
    )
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
    otu_ids, sample_ids = npz["otu_ids"], npz["sample_ids"]
    n_all, n_otu = len(sample_ids), len(otu_ids)
    meta = pd.read_csv(
        os.path.join(args.data, "samples.tsv"),
        sep="\t",
        dtype={"technology": str},
        keep_default_na=False,
    )
    if not np.array_equal(meta["sample_id"].to_numpy(), sample_ids):
        raise SystemExit("samples.tsv and counts.npz are not in the same order")

    prevalence = (
        np.bincount(indices, minlength=n_otu) / n_all
    )  # share of gut samples containing each OTU
    never_in_gut = np.flatnonzero(prevalence == 0)
    say(
        "OTUs seen in at least one gut sample:",
        int((prevalence > 0).sum()),
        "| never seen in gut:",
        len(never_in_gut),
    )

    # same selection code as step 1, so the same samples are chosen
    eligible = np.flatnonzero(
        (meta["n_otus"].to_numpy() >= args.min_otus)
        & (meta["technology"].to_numpy() != "RNAseq")
    )
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(
        eligible, size=min(args.n_samples, len(eligible)), replace=False
    )
    chosen = chosen[np.argsort(meta["n_otus"].to_numpy()[chosen], kind="stable")]
    say(
        "eligible samples:",
        len(eligible),
        "| chosen:",
        len(chosen),
        "| seed:",
        args.seed,
    )
    rng_absent = np.random.default_rng(
        args.seed + 1
    )  # separate stream for drawing absent OTUs

    # ------------------------------------------------------------------ model
    model = MGM2.from_pretrained(args.model, device=device)
    bank = EmbeddingBank(args.bank)  # no fallback file

    frames = []
    for start in range(0, len(chosen), args.batch_size):
        rows = chosen[start : start + args.batch_size]
        prepared = {"without": [], "with": []}
        counts_kept, absent = [], []
        for i in rows:
            s, e = indptr[i], indptr[i + 1]
            present = indices[s:e]
            ids, counts = otu_ids[present], data[s:e].astype(np.float64)
            base = prepare_sample(ids, counts, bank)
            count_of = dict(zip(ids.tolist(), counts.tolist()))
            kept = np.array([count_of[f] for f in base["feature_ids"]])
            alt = dict(base)
            alt["abundance_values"], alt["bins"] = transform(
                kept / float(meta["total_count"].iloc[i])
            )
            prepared["without"].append(base)
            prepared["with"].append(alt)
            counts_kept.append(kept)

            # absent OTUs: never any OTU with a count in this sample, even beyond the 768 cap
            weights = prevalence.copy()
            weights[present] = 0
            k = min(len(present), args.max_absent, int((weights > 0).sum()))
            common = rng_absent.choice(
                n_otu, size=k, replace=False, p=weights / weights.sum()
            )
            other = rng_absent.choice(
                never_in_gut, size=min(k, len(never_in_gut)), replace=False
            )
            picked = np.concatenate([common, other])
            vectors, _ = bank.resolve(otu_ids[picked])
            absent.append(
                dict(
                    index=picked,
                    vectors=vectors,
                    group=[ABSENT_GUT] * len(common) + [ABSENT_OTHER] * len(other),
                )
            )

        for convention, samples in prepared.items():
            batch = collate_samples(samples, device=device)
            batch["selected"] = (batch["input_ids"] >= 0) & batch[
                "attention_mask"
            ].bool()
            identity = torch.from_numpy(
                np.concatenate([a["vectors"] for a in absent])
            ).to(device)
            owner = torch.tensor(
                np.repeat(np.arange(len(rows)), [len(a["index"]) for a in absent]),
                device=device,
            )
            with torch.inference_mode():
                out = model(batch)
                logits, regression = out["cls_reconstruction"]
                logits_abs, regression_abs = model.cls_decoder(
                    out["cls"], identity, owner
                )

            selected = batch["selected"]
            which = selected.nonzero(as_tuple=True)[0].cpu().numpy()
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            regression = regression.float().cpu().numpy()
            true_bin = batch["bins"][selected].cpu().numpy()
            true_value = batch["abundance_values"][selected].cpu().numpy()
            probs_abs = torch.softmax(logits_abs.float(), dim=-1).cpu().numpy()
            regression_abs = regression_abs.float().cpu().numpy()
            owner = owner.cpu().numpy()

            for k, i in enumerate(rows):
                m, a = which == k, owner == k
                sample = samples[k]
                if int(m.sum()) != len(sample["feature_ids"]) or int(a.sum()) != len(
                    absent[k]["index"]
                ):
                    raise SystemExit(
                        "decoder output does not line up with the queried OTUs"
                    )
                present_ids = np.asarray(sample["feature_ids"])
                column_of = {
                    name: j
                    for j, name in zip(
                        indices[indptr[i] : indptr[i + 1]],
                        otu_ids[indices[indptr[i] : indptr[i + 1]]],
                    )
                }
                frame = pd.DataFrame(
                    {
                        "sample_id": sample_ids[i],
                        "convention": convention,
                        "otu_id": np.concatenate(
                            [present_ids, otu_ids[absent[k]["index"]]]
                        ),
                        "group": ["present"] * len(present_ids) + absent[k]["group"],
                        "count": np.concatenate(
                            [counts_kept[k], np.zeros(int(a.sum()))]
                        ),
                        "prevalence": np.concatenate(
                            [
                                prevalence[[column_of[f] for f in present_ids]],
                                prevalence[absent[k]["index"]],
                            ]
                        ),
                        "true_value": np.concatenate(
                            [true_value[m], np.full(int(a.sum()), np.nan)]
                        ),
                        "true_bin": np.concatenate(
                            [true_bin[m], np.full(int(a.sum()), -1)]
                        ).astype(int),
                        "pred_bin": np.concatenate(
                            [probs[m].argmax(1), probs_abs[a].argmax(1)]
                        ),
                        "expected_bin": np.concatenate(
                            [probs[m] @ np.arange(5), probs_abs[a] @ np.arange(5)]
                        ),
                        "pred_value": np.concatenate(
                            [regression[m], regression_abs[a]]
                        ),
                        "p_bin0": np.concatenate([probs[m, 0], probs_abs[a, 0]]),
                        "p_bin4": np.concatenate([probs[m, 4], probs_abs[a, 4]]),
                    }
                )
                frames.append(frame)
        say(
            f"  samples {start + len(rows):>5} of {len(chosen)} | {time.time() - t0:.0f}s"
        )

    per_otu = pd.concat(frames, ignore_index=True)
    per_otu["label"] = np.where(
        per_otu["group"] == "present",
        "present, bin " + per_otu["true_bin"].astype(str),
        per_otu["group"],
    )
    per_otu.to_csv(
        os.path.join(args.out, "per_otu.tsv.gz"),
        sep="\t",
        index=False,
        float_format="%.5g",
    )

    # ---------------------------------------------------------------- summary
    order = [ABSENT_OTHER, ABSENT_GUT] + [f"present, bin {b}" for b in range(5)]
    scores = {
        "decoder: expected bin": "expected_bin",
        "decoder: value": "pred_value",
        "decoder: 1 - P(bin 0)": "not_bin0",
        "reference: prevalence in gut": "prevalence",
    }
    per_otu["not_bin0"] = 1 - per_otu["p_bin0"]
    sample_rows = []

    for convention in ["without", "with"]:
        po = per_otu[per_otu["convention"] == convention]
        present = po[po["group"] == "present"]
        bin0 = present[present["true_bin"] == 0]
        say()
        say(f"== convention: {convention} Unmapped in the total ==")

        say()
        say("1. what the lowest bin (bin 0) is made of")
        share = present.groupby("sample_id")["true_bin"].apply(
            lambda b: float((b == 0).mean())
        )
        say("   share of a sample's OTUs in bin 0:", quartiles(share))
        c = bin0["count"].to_numpy()
        for name, mask in [
            ("1 read", c == 1),
            ("2 reads", c == 2),
            ("3 to 5 reads", (c >= 3) & (c <= 5)),
            ("6 to 20 reads", (c >= 6) & (c <= 20)),
            ("more than 20 reads", c > 20),
        ]:
            say(f"   bin 0 OTUs with {name}: {mask.mean():.3f}")
        lowest = present.groupby("sample_id")["count"].transform("min")
        say(
            f"   bin 0 OTUs at their sample's smallest count: {(bin0['count'] == lowest[bin0.index]).mean():.3f}"
        )
        say(
            f"   bin 0 OTUs at the abundance floor (value -2): {(bin0['true_value'] <= -1.9999).mean():.3f}"
        )

        say()
        say("2. what the decoder says, by group")
        rows = []
        for label in order:
            g = po[po["label"] == label]
            if len(g) == 0:
                continue
            rows.append(
                dict(
                    group=label,
                    n=len(g),
                    says_bin0=(g["pred_bin"] == 0).mean(),
                    says_bin4=(g["pred_bin"] == 4).mean(),
                    mean_p_bin0=g["p_bin0"].mean(),
                    median_expected_bin=g["expected_bin"].median(),
                    value_25=g["pred_value"].quantile(0.25),
                    value_median=g["pred_value"].median(),
                    value_75=g["pred_value"].quantile(0.75),
                )
            )
        say(pd.DataFrame(rows).set_index("group").round(3).to_string())

        say()
        say(
            "3. can present and absent be told apart? AUROC, all samples pooled (0.5 = no, 1.0 = perfectly)"
        )
        pairs = [
            (
                "any present OTU vs " + ABSENT_GUT,
                present,
                po[po["label"] == ABSENT_GUT],
            ),
            ("present in bin 0 vs " + ABSENT_GUT, bin0, po[po["label"] == ABSENT_GUT]),
            (
                "any present OTU vs " + ABSENT_OTHER,
                present,
                po[po["label"] == ABSENT_OTHER],
            ),
            (
                "present in bin 0 vs " + ABSENT_OTHER,
                bin0,
                po[po["label"] == ABSENT_OTHER],
            ),
        ]
        rows = [
            dict(
                comparison=name,
                **{title: auroc(pos[col], neg[col]) for title, col in scores.items()},
            )
            for name, pos, neg in pairs
        ]
        say(pd.DataFrame(rows).set_index("comparison").round(3).to_string())

        for sid, g in po.groupby("sample_id", sort=False):
            pos = g[(g["group"] == "present") & (g["true_bin"] == 0)]
            neg = g[g["label"] == ABSENT_GUT]
            sample_rows.append(
                dict(
                    sample_id=sid,
                    convention=convention,
                    n_bin0=len(pos),
                    n_absent_common=len(neg),
                    auroc_expected_bin=auroc(pos["expected_bin"], neg["expected_bin"]),
                    auroc_value=auroc(pos["pred_value"], neg["pred_value"]),
                    auroc_prevalence=auroc(pos["prevalence"], neg["prevalence"]),
                )
            )
        ps = pd.DataFrame([r for r in sample_rows if r["convention"] == convention])
        say()
        say("   the hard case, within each sample: present in bin 0 vs " + ABSENT_GUT)
        say("   decoder, expected bin:       ", quartiles(ps["auroc_expected_bin"]))
        say("   decoder, value:              ", quartiles(ps["auroc_value"]))
        say("   reference, prevalence in gut:", quartiles(ps["auroc_prevalence"]))

        say()
        say(
            "4. inside bin 0: does the decoder see differences between very low counts?"
        )
        rows = []
        for name, mask in [
            ("1 read", c == 1),
            ("2 reads", c == 2),
            ("3 to 5 reads", (c >= 3) & (c <= 5)),
            ("6 to 20 reads", (c >= 6) & (c <= 20)),
            ("more than 20 reads", c > 20),
        ]:
            g = bin0[mask]
            if len(g):
                rows.append(
                    dict(
                        count=name,
                        n=len(g),
                        mean_p_bin0=g["p_bin0"].mean(),
                        mean_expected_bin=g["expected_bin"].mean(),
                        mean_value=g["pred_value"].mean(),
                        mean_actual_value=g["true_value"].mean(),
                    )
                )
        say(pd.DataFrame(rows).set_index("count").round(3).to_string())

    pd.DataFrame(sample_rows).to_csv(
        os.path.join(args.out, "per_sample.tsv"),
        sep="\t",
        index=False,
        float_format="%.5g",
    )
    say()
    say(f"done in {time.time() - t0:.0f}s; files in {args.out}")
    with open(os.path.join(args.out, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
