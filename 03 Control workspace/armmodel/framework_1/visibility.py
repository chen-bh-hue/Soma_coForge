"""Summarize target visibility in the rendered observations."""
import csv
import json
from collections import defaultdict
import numpy as np
from framework_1.oracle import ROOT


def main():
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    groups=defaultdict(lambda:[0,0])
    for row in rows:
        path=ROOT/"framework_1/vision"/row["split"]/(row["episode_id"]+".npz")
        with np.load(path) as data:
            mask=data["target_mask"]
            group=groups[row["batch_id"]]
            group[0]+=len(mask)
            group[1]+=int(mask.any(axis=(1,2)).sum())
    report={name:dict(frames=n,visible=v,visible_fraction=v/n) for name,(n,v) in groups.items()}
    (ROOT/"framework_1/reports/visibility.json").write_text(json.dumps(report,indent=2))
    print(sum(v[0] for v in groups.values()),"frames")


if __name__=="__main__":
    main()
