"""Evaluate source impulse and 5 ms contact-bin diagnostics on held-out windows."""
import argparse
import json
import torch
from torch.utils.data import DataLoader
from framework_1.train import collate, subset
from framework_1.model import SourceModel
from framework_1.oracle import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--windows", type=int, default=4096)
    parser.add_argument("--threshold", type=float, default=1e-5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = ROOT / "framework_1/runs" / args.run
    ckpt = torch.load(folder / "best.pt", map_location=device, weights_only=False)
    model = SourceModel(ckpt["config"]["mode"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if hasattr(model,"contact_head"):
        model.contact_head.capture_logits=True
    loader = DataLoader(subset("test", args.windows, 44), batch_size=128, collate_fn=collate)
    error = torch.zeros(5, 5, 2, device=device)
    tp = torch.zeros(5, device=device)
    fp = torch.zeros_like(tp)
    fn = torch.zeros_like(tp)
    time_error = torch.zeros(5, device=device)
    matched = torch.zeros_like(tp)
    gate_counts = torch.zeros(3,5,device=device)
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            _, predicted = model(batch)
            target = batch["source_impulse"]
            error += (predicted-target).reshape(-1,5,5,2,3).norm(dim=-1).sum(0)
            p = predicted[...,:3].norm(dim=-1) > args.threshold
            t = target[...,:3].norm(dim=-1) > args.threshold
            tp += (p & t).sum((0,1))
            fp += (p & ~t).sum((0,1))
            fn += (~p & t).sum((0,1))
            if hasattr(model,"contact_head"):
                valid=torch.cat((batch["gripper_present"][:,-1].repeat_interleave(2,dim=-1),
                    batch["environment_present"][:,-1,None]),dim=-1).bool()
                gate=(model.contact_head.contact_logits.transpose(1,2)>0)&valid[:,None]
                gate_counts[0]+=(gate&t).sum((0,1))
                gate_counts[1]+=(gate&~t).sum((0,1))
                gate_counts[2]+=(~gate&t).sum((0,1))
            bins = torch.arange(5, device=device)[None,:,None]
            first_p = torch.where(p,bins,5).amin(1)
            first_t = torch.where(t,bins,5).amin(1)
            both = (first_p<5) & (first_t<5)
            time_error += ((first_p-first_t).abs()*both*5).sum(0)
            matched += both.sum(0)
            count += len(predicted)
    def values(x):
        return x.cpu().tolist()
    result = {
        "windows": count, "test_sampling_seed": 44,
        "threshold_Ns": args.threshold,
        "source_order": ["gripper0_left","gripper0_right","gripper1_left","gripper1_right","environment"],
        "mean_error_by_horizon_source_Ns_Nms": values(error/count),
        "precision_by_source": values(tp/(tp+fp).clamp_min(1)),
        "recall_by_source": values(tp/(tp+fn).clamp_min(1)),
        "f1_by_source": values(2*tp/(2*tp+fp+fn).clamp_min(1)),
        "matched_first_contact_mae_ms_by_source": values(time_error/matched.clamp_min(1)),
        "matched_first_contact_counts": values(matched),
        "timing_note": "First active 5 ms bin within the forecast; unmatched events excluded from timing MAE."
    }
    if hasattr(model,"contact_head"):
        result["gate_f1_by_source"]=values(2*gate_counts[0]/(2*gate_counts[0]+gate_counts[1]+gate_counts[2]).clamp_min(1))
    (folder/"contact_diagnostics.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(args.run, "saved contact diagnostics", flush=True)


if __name__ == "__main__":
    main()
