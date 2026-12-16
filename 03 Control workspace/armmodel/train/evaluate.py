"""Evaluate historical training runs and save their reports beside the checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from pickle import UnpicklingError

import torch
from torch.nn import functional as F

from mujoco_simu.learning_dataset import INDEX, PredictionDataset
from .fit import METRIC_NAMES, ROOT, _device, _loader, _model, _write_json
from .model import MODEL_INPUTS


HORIZON_MS = (5, 10, 15, 20, 25)
CHECKPOINTS = ("best", "last")
SPLITS = ("validation", "test")


def _inference_signature(state):
    """Identical weights and decoding scales need only one forward pass."""
    config = state["config"]
    digest = sha256(json.dumps({k:config[k] for k in ("points","hidden_dim","point_dim")},
                               sort_keys=True).encode())
    for name,tensor in sorted({**state["model"],"target_scale":state["target_scale"]}.items()):
        digest.update(repr((name,str(tensor.dtype),tuple(tensor.shape))).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _history(run, states):
    path = run/"metrics.json"
    recorded = json.loads(path.read_text(encoding="utf8")) if path.is_file() else []
    history = max([recorded,*(state["history"] for state in states.values())],key=len)
    if not history:
        raise ValueError("No completed training epochs in this run.")
    if history != recorded:
        _write_json(path,history)
    rows = []
    for entry in history:
        train,validation = entry["train"],entry["validation"]
        row = dict(epoch=entry["epoch"],learning_rate=entry["lr"],train_loss=train["loss"],
                   train_windows=train["windows"],validation_loss=validation["loss"],
                   validation_windows=validation["windows"])
        for metric in METRIC_NAMES:
            for index,horizon in enumerate(HORIZON_MS):
                values = validation.get("by_horizon",{}).get(metric)
                row[f"validation_{metric}_{horizon}ms"] = values[index] if values else ""
        rows.append(row)
    temporary = run/"training_history.csv.tmp"
    with temporary.open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(run/"training_history.csv")
    return len(rows)


def _scan(runs, selected):
    groups, problems = defaultdict(list), []
    for run in runs:
        files = {label:run/f"{label}.pt" for label in CHECKPOINTS if (run/f"{label}.pt").is_file()}
        if not files:
            problems.append(f"{run}: no best.pt or last.pt")
            continue
        states, hashes = {},{}
        for label,path in files.items():
            try:
                payload = path.read_bytes()
                states[label] = torch.load(BytesIO(payload),map_location="cpu",weights_only=True)
                hashes[label] = sha256(payload).hexdigest()
            except (OSError,RuntimeError,ValueError,EOFError,UnpicklingError) as error:
                problems.append(f"{path}: {error}")
        if not states:
            continue
        try:
            epochs = _history(run,states)
        except (OSError,KeyError,ValueError) as error:
            problems.append(f"{run}: {error}")
            continue
        for label in selected:
            if label not in states:
                print(f"{run.name}: {label}.pt unavailable",flush=True)
                continue
            state = states[label]
            try:
                path = (ROOT/state["config"]["dataset"]).resolve()
                fingerprint = sha256((path/INDEX).read_bytes()).hexdigest()
                if fingerprint != state["fingerprint"]:
                    raise ValueError(f"{label}.pt and dataset index do not match")
                groups[path].append(dict(run=run,label=label,checkpoint=files[label],state=state,epochs=epochs,
                                         checkpoint_sha256=hashes[label],
                                         signature=_inference_signature(state)))
            except (OSError,RuntimeError,KeyError,ValueError) as error:
                problems.append(f"{run}: {error}")
    return groups,problems


def _score_group(dataset, configs, models, scales, device, limit, batch_size, workers, split):
    points = max(config["points"] for config in configs.values())
    loader = _loader(dataset,dict(seed=0,points=points,batch_size=batch_size,workers=workers),device,limit)
    loss_sum = {key:torch.zeros((),dtype=torch.float64,device=device) for key in models}
    errors = {key:torch.zeros((5,6),dtype=torch.float64,device=device) for key in models}
    count = 0
    with torch.inference_mode():
        for step,batch in enumerate(loader,1):
            x = {key:batch[key].to(device,non_blocking=True) for key in MODEL_INPUTS}
            y = batch["target"].to(device,non_blocking=True)
            for key,model in models.items():
                n = configs[key]["points"]
                inputs = {**x,"object_points":x["object_points"][:,:n],
                          "environment_points":x["environment_points"][:,:n]}
                scale = scales[key]
                predicted = model(inputs)
                loss_sum[key] += F.smooth_l1_loss(predicted,y/scale)*len(y)
                errors[key] += (predicted*scale-y).reshape(-1,5,6,3).norm(dim=-1).sum(dim=0)
            count += len(y)
            if step%200 == 0:
                print(f"  {split}: {count:,} windows",flush=True)
    reports = {}
    for key in models:
        loss = (loss_sum[key]/count).item()
        metrics = (errors[key]/count).cpu().numpy()
        if not math.isfinite(loss) or not all(math.isfinite(value) for value in metrics.flat):
            raise FloatingPointError(f"Non-finite {split} metrics for {key}")
        metrics[:,0] *= 1000.
        reports[key] = dict(loss=loss,windows=count,
                            by_horizon={metric:metrics[:,i].tolist() for i,metric in enumerate(METRIC_NAMES)})
    return reports


def _save_report(entry, split, dataset, selected, device, report, limit):
    run, label, state = entry["run"],entry["label"],entry["state"]
    result = dict(
        schema_version=1,run=run.name,checkpoint=entry["checkpoint"].name,
        checkpoint_sha256=entry["checkpoint_sha256"],
        checkpoint_epoch=state["history"][-1]["epoch"],training_epochs=entry["epochs"],
        inference_signature=entry["signature"],dataset=state["config"]["dataset"],
        dataset_index_sha256=state["fingerprint"],split=split,split_windows=len(dataset),
        selection=selected,device=str(device),points_per_cloud=state["config"]["points"],
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),horizons_ms=list(HORIZON_MS),**report,
    )
    output = run/"evaluation"
    output.mkdir(exist_ok=True)
    suffix = f"_sample_{limit}" if selected=="evenly_spaced_sample" else ""
    destination = output/f"{label}_{split}{suffix}.json"
    _write_json(destination,result)
    return destination


def _render_figures(targets):
    from .evaluation_figures import render_run

    paths, problems = [], []
    for run,sample_limit in dict.fromkeys(targets):
        try:
            paths.extend(render_run(run,sample_limit=sample_limit))
        except (OSError,KeyError,ValueError) as error:
            problems.append(f"{run}: figures: {error}")
    return paths,problems


def evaluate_runs(runs, *, splits=SPLITS, checkpoints=CHECKPOINTS, limit=None,
                  device_name="auto", batch_size=128, workers=0):
    runs = list(runs)
    if not runs:
        raise ValueError("No training runs found.")
    device = _device(device_name)
    groups,problems = _scan(runs,checkpoints)
    written = []
    for path,entries in groups.items():
        configs, models, scales = {},{},{}
        for entry in entries:
            key = entry["signature"]
            if key not in models:
                state = entry["state"]
                configs[key] = state["config"]
                model = _model(configs[key],device)
                model.load_state_dict(state["model"])
                models[key] = model.eval()
                scales[key] = state["target_scale"].to(device)
        for split in splits:
            dataset = PredictionDataset(path,split)
            selected = "all_windows" if limit is None or limit>=len(dataset) else "evenly_spaced_sample"
            print(f"{split}: {len(entries)} checkpoints, {len(models)} distinct models, "
                  f"{min(len(dataset),limit) if limit is not None else len(dataset):,} windows, {device}",flush=True)
            reports = _score_group(dataset,configs,models,scales,device,limit,batch_size,workers,split)
            for entry in entries:
                written.append(_save_report(entry,split,dataset,selected,device,reports[entry["signature"]],limit))
    figure_paths, figure_errors = _render_figures(
        (path.parent.parent,limit if "_sample_" in path.stem else None) for path in written
    )
    print(f"Wrote {len(figure_paths)} figure and table files.",flush=True)
    problems.extend(figure_errors)
    return written,problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir",type=Path,default=ROOT/"train/runs")
    parser.add_argument("--run",action="append",type=Path,help="Evaluate this run; repeat for several runs")
    parser.add_argument("--split",action="append",choices=SPLITS,help="Repeat to select multiple splits")
    parser.add_argument("--checkpoint",choices=(*CHECKPOINTS,"both"),default="both")
    parser.add_argument("--limit",type=int,help="Evaluate evenly spaced windows for a quick check")
    parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--workers",type=int,default=0)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--plots-only",action="store_true",help="Regenerate figures from existing reports")
    args = parser.parse_args()
    if args.batch_size<1 or args.workers<0 or (args.limit is not None and args.limit<1):
        parser.error("Use a positive batch size and sample limit, and nonnegative workers.")
    runs = args.run or sorted(path for path in args.runs_dir.iterdir() if path.is_dir())
    runs = [path.resolve() for path in runs]
    if args.plots_only:
        paths,problems = _render_figures((run,args.limit) for run in runs)
        print(f"Wrote {len(paths)} figure and table files.",flush=True)
    else:
        paths,problems = evaluate_runs(
            runs,splits=tuple(dict.fromkeys(args.split or SPLITS)),
            checkpoints=CHECKPOINTS if args.checkpoint=="both" else (args.checkpoint,),limit=args.limit,
            device_name=args.device,batch_size=args.batch_size,workers=args.workers,
        )
        print(f"Wrote {len(paths)} evaluation reports.",flush=True)
    for issue in problems:
        print(issue,flush=True)
    if problems or not paths:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
