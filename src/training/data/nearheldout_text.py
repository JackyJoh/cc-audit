"""
Pulls the text of the general pages that 0.6 dedup removed as near-copies of a
held-out page, for an exploratory test added after the main results.

Held-out pages come from pages kept at 0.6, so repeated pages are underrepresented
in them. These pages are repeated by definition, and neither model trained on them
or on anything in their group: 0.6 removed them, and drop_09_pages.npy dropped
the ones 0.9 kept. Every such page is taken, with no sampling.

Same steps as heldout_text.py, whose extract this reuses.

Runs in the training environment (~/venvs/train on HiPerGator), on CPU, from the
repo folder.

Usage:
  python -u src/training/data/nearheldout_text.py [--workers 16]

Reads:
  data/source/training/heldout_pages.npy   held-out page IDs
  data/source/dedup/removed_0.6.npy        removed pages: id, kept_id
  data/source/dedup/pages.npy              id, bucket, file, words
  data/source/dedup/files.txt              text file names
  data/source/pages/*.jsonl.gz             the text files

Outputs (data/source/training/):
  nearheldout.jsonl.gz   one JSON line per page: id, kept_id (its held-out page), text

Prints: pages and groups picked, the largest group, text files to read, progress
every PRINT_EVERY files.
"""
import argparse
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from heldout_text import DEDUP, OUT, PAGES, PRINT_EVERY, extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16, help="text files read at once")
    args = ap.parse_args()

    pages = np.load(f"{DEDUP}/pages.npy")
    general = pages[pages["bucket"] == 0]
    removed_06 = np.load(f"{DEDUP}/removed_0.6.npy")
    heldout = np.load(f"{OUT}/heldout_pages.npy")

    picked = removed_06[np.isin(removed_06["kept_id"], heldout)
                        & np.isin(removed_06["id"], general["id"])]
    kept, group_sizes = np.unique(picked["kept_id"], return_counts=True)
    print(f"{len(picked):,} general near-copies of {len(kept):,} held-out pages, "
          f"largest group {group_sizes.max():,}")

    kept_of = dict(zip(picked["id"].tolist(), picked["kept_id"].tolist()))
    rows = general[np.isin(general["id"], picked["id"])]
    with open(f"{DEDUP}/files.txt", encoding="utf-8") as f:
        names = [line.strip() for line in f]

    ids_per_file = defaultdict(set)
    for page_id, file_i in zip(rows["id"].tolist(), rows["file"].tolist()):
        ids_per_file[file_i].add(page_id)

    files = sorted(ids_per_file)
    paths = [f"{PAGES}/{names[i]}.jsonl.gz" for i in files]
    print(f"{len(files):,} text files to read")

    found = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = pool.map(extract, paths, [ids_per_file[i] for i in files])
        for done, pages_found in enumerate(tasks, 1):
            found.extend(pages_found)
            if done % PRINT_EVERY == 0:
                print(f"{done:,} / {len(files):,} text files, {len(found):,} pages")

    if len(found) != len(picked):
        sys.exit(f"found {len(found):,} of the {len(picked):,} pages; nothing saved")

    out = f"{OUT}/nearheldout.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for page_id, text in found:
            f.write(json.dumps({"id": page_id, "kept_id": kept_of[page_id], "text": text}) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
