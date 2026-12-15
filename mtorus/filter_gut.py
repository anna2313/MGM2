#!/usr/bin/env python
"""Select human gut samples from the MicrobeAtlas 99% OTU table.

Rule (all three must hold):
  1. the sample is in the OTU table,
  2. its environment is exactly "animal;human" (no second environment),
  3. "gut" is one of its tags (third column of samples.env.info.tsv).

Outputs, written to --out:
  samples.tsv   one row per selected sample: metadata and per-sample statistics
  counts.npz    sparse counts (samples x OTUs, CSR layout) WITHOUT the Unmapped row
  summary.txt   the numbers printed at the end of the run

The Unmapped count is kept per sample in samples.tsv, not in the matrix.
"""

import argparse
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

ROOT = "/cluster/work/grlab/projects/mtorus_modelling"
TOP_K = 768  # MGM2 keeps at most this many OTUs per sample


def decode(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def load_sample_info(path):
    """Read samples.env.info.tsv by column position (the header is unreliable)."""
    info = pd.read_csv(
        path,
        sep="\t",
        header=None,
        skiprows=1,
        usecols=[0, 1, 2, 3, 4, 6],
        names=["sample_id", "environment", "tags", "technology", "keywords", "project"],
        dtype=str,
        keep_default_na=False,
        quoting=3,
    )
    return info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--table",
        default=f"{ROOT}/microbe_atlas/samples-otus.99.mapped.metag.minfilter.refilt.biom",
    )
    ap.add_argument("--info", default=f"{ROOT}/microbe_atlas/samples.env.info.tsv")
    ap.add_argument("--out", default=f"{ROOT}/outputs/gut_human")
    ap.add_argument(
        "--block", type=int, default=50_000, help="samples read from the table per step"
    )
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def say(*parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        lines.append(text)

    # ------------------------------------------------------------------ metadata
    info = load_sample_info(args.info)
    say("rows in sample info file:", len(info))

    tag_lists = info["tags"].str.split(";")
    has_gut = tag_lists.apply(lambda tags: "gut" in tags)
    human_only = info["environment"] == "animal;human"
    human_any = info["environment"].str.contains("animal;human", regex=False)

    say("labeled gut, human only:", int((has_gut & human_only).sum()))
    say(
        "labeled gut, human plus another environment (excluded):",
        int((has_gut & human_any & ~human_only).sum()),
    )

    chosen = info[has_gut & human_only].copy()
    chosen["is_infant"] = tag_lists[chosen.index].apply(
        lambda tags: ("infant" in tags) or ("baby" in tags)
    )
    if chosen["sample_id"].duplicated().any():
        say(
            "WARNING: duplicated sample ids in the info file; keeping the first of each"
        )
        chosen = chosen.drop_duplicates("sample_id")
    chosen = chosen.set_index("sample_id")

    # --------------------------------------------------------------------- table
    f = h5py.File(args.table, "r")
    otu_ids = np.array(decode(f["observation/ids"][:]))
    sample_ids = decode(f["sample/ids"][:])
    n_rows, n_samples = len(otu_ids), len(sample_ids)
    say("table: rows", n_rows, "| samples", n_samples)

    unmapped_hits = np.flatnonzero(otu_ids == "Unmapped")
    if len(unmapped_hits) != 1:
        sys.exit(f"Expected exactly one 'Unmapped' row, found {len(unmapped_hits)}")
    unmapped_row = int(unmapped_hits[0])
    kept_otu_ids = np.delete(otu_ids, unmapped_row)

    # columns of the table that belong to chosen samples, in table order
    wanted = set(chosen.index)
    sel_cols = np.array(
        [j for j, sid in enumerate(sample_ids) if sid in wanted], dtype=np.int64
    )
    say("chosen samples present in the table:", len(sel_cols), "of", len(chosen))

    indptr = f["sample/matrix/indptr"][:].astype(np.int64)
    data_ds = f["sample/matrix/data"]
    index_ds = f["sample/matrix/indices"]

    out_data, out_index, out_len = [], [], []
    keep_cols = []
    total_count, unmapped_count, n_otus, top_share = [], [], [], []
    all_integer = True
    dropped_empty = 0

    for a in range(0, n_samples, args.block):
        b = min(a + args.block, n_samples)
        cols = sel_cols[np.searchsorted(sel_cols, a) : np.searchsorted(sel_cols, b)]
        if len(cols) == 0:
            continue
        lo, hi = indptr[cols[0]], indptr[cols[-1] + 1]
        values = data_ds[lo:hi]
        rows = index_ds[lo:hi]
        for j in cols:
            s, e = indptr[j] - lo, indptr[j + 1] - lo
            v, r = values[s:e], rows[s:e]
            if all_integer and not np.array_equal(v, np.round(v)):
                all_integer = False
            is_unmapped = r == unmapped_row
            un = float(v[is_unmapped].sum())
            v, r = v[~is_unmapped], r[~is_unmapped]
            positive = v > 0
            v, r = v[positive], r[positive]
            if len(v) == 0:  # nothing but Unmapped: cannot be embedded
                dropped_empty += 1
                continue
            otu_total = float(v.sum())
            if len(v) > TOP_K:
                top = float(np.partition(v, -TOP_K)[-TOP_K:].sum())
            else:
                top = otu_total
            order = np.argsort(r, kind="stable")
            r = r[order]
            r = r - (r > unmapped_row)  # shift indices past the removed row
            out_data.append(v[order])
            out_index.append(r.astype(np.int32))
            out_len.append(len(v))
            keep_cols.append(j)
            total_count.append(otu_total + un)
            unmapped_count.append(un)
            n_otus.append(len(v))
            top_share.append(top / otu_total)
        say(
            f"  read samples {a:>9,} to {b:>9,} | selected so far {len(keep_cols):,} | {time.time() - t0:.0f}s"
        )

    if not keep_cols:
        sys.exit("No samples selected; nothing written.")

    data = np.concatenate(out_data)
    indices = np.concatenate(out_index)
    out_indptr = np.concatenate([[0], np.cumsum(out_len)]).astype(np.int64)
    if all_integer:
        data = data.astype(
            np.int64 if data.max() > np.iinfo(np.int32).max else np.int32
        )
    kept_ids = np.array([sample_ids[j] for j in keep_cols])

    # --------------------------------------------------------------------- write
    table = chosen.loc[kept_ids].reset_index()
    table["total_count"] = total_count
    table["unmapped_count"] = unmapped_count
    table["unmapped_fraction"] = table["unmapped_count"] / table["total_count"]
    table["n_otus"] = n_otus
    table["top768_share"] = top_share
    table = table[
        [
            "sample_id",
            "project",
            "technology",
            "tags",
            "is_infant",
            "total_count",
            "unmapped_count",
            "unmapped_fraction",
            "n_otus",
            "top768_share",
            "keywords",
        ]
    ]
    table.to_csv(os.path.join(args.out, "samples.tsv"), sep="\t", index=False)

    np.savez_compressed(
        os.path.join(args.out, "counts.npz"),
        data=data,
        indices=indices,
        indptr=out_indptr,
        shape=np.array([len(kept_ids), len(kept_otu_ids)], dtype=np.int64),
        sample_ids=kept_ids,
        otu_ids=kept_otu_ids,
    )

    # ------------------------------------------------------------------- summary
    def quantiles(x):
        q = np.quantile(np.asarray(x, dtype=float), [0.05, 0.25, 0.5, 0.75, 0.95])
        return "5%={:.3g} 25%={:.3g} median={:.3g} 75%={:.3g} 95%={:.3g}".format(*q)

    say()
    say("== result ==")
    say("samples written:", len(kept_ids))
    say("samples dropped because they held only Unmapped:", dropped_empty)
    say("OTU columns (Unmapped removed):", len(kept_otu_ids))
    say("non-zero entries:", len(data))
    say("values are whole counts:", all_integer)
    say("projects:", table["project"].nunique())
    say("infant or baby tagged:", int(table["is_infant"].sum()))
    say(
        "technology:",
        table["technology"].replace("", "(blank)").value_counts().to_dict(),
    )
    say("largest projects:", table["project"].value_counts().head(10).to_dict())
    say("Unmapped fraction:", quantiles(table["unmapped_fraction"]))
    say(
        "  infants only:   ",
        (
            quantiles(table.loc[table["is_infant"], "unmapped_fraction"])
            if table["is_infant"].any()
            else "none"
        ),
    )
    say("OTUs per sample:  ", quantiles(table["n_otus"]))
    say("samples with more than 768 OTUs:", int((table["n_otus"] > TOP_K).sum()))
    say(
        "top-768 share of OTU counts, lowest values:",
        np.sort(table["top768_share"].to_numpy())[:5].round(4).tolist(),
    )
    say("total reads per sample:", quantiles(table["total_count"]))
    say(f"done in {time.time() - t0:.0f}s; files in {args.out}")

    with open(os.path.join(args.out, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
