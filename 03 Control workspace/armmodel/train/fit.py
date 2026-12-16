"""Train or evaluate the baseline from the command line or a notebook."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, default_collate

from mujoco_simu.learning_dataset import INDEX, POINTS, PredictionDataset
from .model import MODEL_INPUTS, DynamicsModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT/"train/config.json"
METRIC_NAMES = ("position_mm", "rotation_vector_rad", "linear_velocity_m_s",
                "angular_velocity_rad_s", "linear_acceleration_m_s2", "angular_acceleration_rad_s2")


def load_config(path=DEFAULT_CONFIG, *, smoke=False):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    if smoke:
        config.update(epochs=1,batch_size=8,points=256,workers=0,
                      train_windows=64,validation_windows=32,scale_windows=64)
    return config


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed%(2**32))
    torch.manual_seed(seed)


def _device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _loader(dataset, config, device, limit, seed=None):
    generator = torch.Generator().manual_seed(config["seed"] if seed is None else seed)
    if seed is not None:
        indices = torch.randperm(len(dataset),generator=generator)
        dataset = Subset(dataset,indices[:limit].tolist())
    elif limit is not None and limit < len(dataset):
        indices = np.linspace(0,len(dataset)-1,num=limit,dtype=np.int64)
        dataset = Subset(dataset,indices.tolist())
    return DataLoader(dataset,batch_size=config["batch_size"],num_workers=config["workers"],
                      pin_memory=device.type=="cuda",generator=generator,
                      collate_fn=partial(_collate,points=config["points"]))


def _collate(samples, points):
    return default_collate([
        {key:sample[key][:points] if key in ("object_points","environment_points") else sample[key]
         for key in (*MODEL_INPUTS,"target")}
        for sample in samples
    ])


def _target_scale(dataset, config):
    rng = np.random.default_rng(config["seed"])
    picks = rng.choice(len(dataset),size=min(config["scale_windows"],len(dataset)),replace=False)
    target = np.stack([dataset[int(index)]["target"] for index in picks]).astype(np.float64)
    rms = np.sqrt(np.mean(target**2,axis=(0,1)))
    floors = np.repeat([1e-4,1e-3,1e-2,.05,.5,1.],3)
    return torch.tensor(np.maximum(rms,floors),dtype=torch.float32)


def _epoch(model, loader, scale, config, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((),device=device)
    metrics = torch.zeros((5,6),device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            y = batch["target"].to(device,non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predicted = model({key:batch[key].to(device,non_blocking=True) for key in MODEL_INPUTS})
            loss = F.smooth_l1_loss(predicted,y/scale)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),config["grad_clip"],error_if_nonfinite=True)
                optimizer.step()
            total_loss += loss.detach()*len(y)
            if not training:
                metrics += (predicted*scale-y).reshape(-1,5,6,3).norm(dim=-1).sum(dim=0)
            count += len(y)
    average = (total_loss/count).item()
    if not math.isfinite(average):
        raise FloatingPointError("The epoch produced a non-finite loss.")
    report = dict(loss=average,windows=count)
    if not training:
        metrics = (metrics/count).cpu().numpy()
        metrics[:,0] *= 1000.
        report["by_horizon"] = {key:metrics[:,i].tolist() for i,key in enumerate(METRIC_NAMES)}
    return report


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    temporary.replace(path)


def _checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value,temporary)
    temporary.replace(path)


def _model(config, device):
    return DynamicsModel(config["hidden_dim"],config["point_dim"]).to(device)


def fit(config, *, run_dir=None, resume=None):
    config = config.copy()
    if not 1<=config["points"]<=POINTS:
        raise ValueError(f"points must be in [1, {POINTS}]")
    for key in ("epochs","batch_size","train_windows","validation_windows","scale_windows"):
        if config[key]<1:
            raise ValueError(f"{key} must be positive")
    if config["workers"]<0 or config["seed"]<0:
        raise ValueError("workers and seed must be non-negative")
    dataset_path = ROOT/config["dataset"]
    fingerprint = sha256((dataset_path/INDEX).read_bytes()).hexdigest()
    train = PredictionDataset(dataset_path,"train")
    validation = PredictionDataset(dataset_path,"validation")
    device = _device(config["device"])
    _seed(config["seed"])
    model = _model(config,device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config["epochs"])
    best, history = math.inf, []
    if resume:
        resume = Path(resume).resolve()
        saved = torch.load(resume,map_location="cpu",weights_only=True)
        if saved["fingerprint"]!=fingerprint or saved["config"]!=config:
            raise ValueError("Resume requires the original config and training dataset index.")
        if resume.name!="last.pt" or run_dir is not None:
            raise ValueError("Resume from last.pt in its original run directory.")
        directory = resume.parent
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best, scale = saved["history"],saved["best_validation_loss"],saved["target_scale"].to(device)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = Path(run_dir).resolve() if run_dir else ROOT/"train/runs"/stamp
        directory.mkdir(parents=True,exist_ok=False)
        _write_json(directory/"config.json",config)
        _write_json(directory/"environment.json",dict(
            python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
            device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor(),
            cuda=torch.version.cuda,dataset_index_sha256=fingerprint,
        ))
        scale = _target_scale(train,config).to(device)
    val_loader = _loader(validation,config,device,config["validation_windows"])
    print(f"device={device}  run={directory}",flush=True)
    for epoch in range(len(history),config["epochs"]):
        epoch_seed = config["seed"]+epoch
        _seed(epoch_seed)
        train_report = _epoch(model,_loader(train,config,device,config["train_windows"],epoch_seed),
                              scale,config,device,optimizer)
        validation_report = _epoch(model,val_loader,scale,config,device)
        history.append(dict(epoch=epoch+1,lr=optimizer.param_groups[0]["lr"],
                            train=train_report,validation=validation_report))
        scheduler.step()
        improved = validation_report["loss"] < best
        best = min(best,validation_report["loss"])
        state = dict(config=config,fingerprint=fingerprint,model=model.state_dict(),optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(),target_scale=scale.cpu(),history=history,best_validation_loss=best)
        if improved:
            _checkpoint(directory/"best.pt",state)
        _checkpoint(directory/"last.pt",state)
        _write_json(directory/"metrics.json",history)
        print(f"epoch {epoch+1}/{config['epochs']}  train={train_report['loss']:.5f}  "
              f"validation={validation_report['loss']:.5f}",flush=True)
    return directory,history


def evaluate(checkpoint, split="test", limit=None, *, device=None):
    checkpoint = Path(checkpoint).resolve()
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    config = state["config"]
    dataset_path = ROOT/config["dataset"]
    fingerprint = sha256((dataset_path/INDEX).read_bytes()).hexdigest()
    if fingerprint!=state["fingerprint"]:
        raise ValueError("Checkpoint and training dataset index do not match.")
    device = _device(device or config["device"])
    model = _model(config,device)
    model.load_state_dict(state["model"])
    dataset = PredictionDataset(dataset_path,split)
    return _epoch(model,_loader(dataset,config,device,limit),state["target_scale"].to(device),config,device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--smoke",action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume",type=Path)
    mode.add_argument("--evaluate",type=Path)
    parser.add_argument("--split",choices=("validation","test"),default="test")
    parser.add_argument("--eval-windows",type=int)
    parser.add_argument("--eval-device",help="Override the checkpoint's device for evaluation")
    args = parser.parse_args()
    if args.evaluate:
        if args.eval_windows is not None and args.eval_windows<1:
            parser.error("--eval-windows must be positive")
        report = evaluate(args.evaluate,args.split,args.eval_windows,device=args.eval_device)
        print(json.dumps(report,indent=2))
    else:
        path = args.config or (args.resume.resolve().parent/"config.json" if args.resume else DEFAULT_CONFIG)
        fit(load_config(path,smoke=args.smoke),run_dir=args.run_dir,resume=args.resume)


if __name__ == "__main__":
    main()
