"""Matched warm-start comparison of blockwise physical parameter search."""
import argparse
import copy
import csv
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from framework_1.adaptive import objective
from framework_1.model import SourceModel
from framework_1.data import SourceDataset
from framework_1.train import collate
from framework_1.oracle import ROOT

OPS=("D0_R0","D1_R1","D1_R3","D2_R4")


def data_pool(device):
    ds=SourceDataset("train")
    rng=np.random.default_rng(1701)
    episodes=ds.base.episodes
    groups={}
    for i,ep in enumerate(episodes):
        groups.setdefault(ep["batch_id"],[]).append(i)
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        parent={r["episode_id"]:r["source_episode_id"] for r in csv.DictReader(f)}
    def root(episode):
        seen=set()
        while parent.get(episode) and episode not in seen:
            seen.add(episode)
            episode=parent[episode]
        return episode
    roots=[root(ep["episode_id"]) for ep in episodes]
    held_roots=set()
    for ids in groups.values():
        unique=sorted({roots[i] for i in ids})
        shuffled=rng.permutation(unique)
        held_roots.update(shuffled[:max(1,len(unique)//20)].tolist())
    held={i for i,r in enumerate(roots) if r in held_roots}
    train_ids=[i for i in range(len(episodes)) if i not in held]
    def choose(ids,n):
        selected=[]
        for _ in range(n):
            ep=episodes[int(rng.choice(ids))]
            selected.append(ep["window_start"]+int(rng.integers(ep["window_count"])))
        return selected
    def load(indices):
        chunks=[collate([ds[i] for i in indices[s:s+128]]) for s in range(0,len(indices),128)]
        return {k:torch.cat([c[k] for c in chunks]).to(device) for k in chunks[0]}
    # Equal numbers per scene make the scheduling score scene-balanced.
    held_indices=[]
    labels=[]
    for group,ids in enumerate(groups.values()):
        candidates=[i for i in ids if i in held]
        picks=choose(candidates, max(16,512//len(groups)))
        held_indices.extend(picks)
        labels.extend([group]*len(picks))
    return load(choose(train_ids,8192)),load(held_indices),torch.tensor(labels,device=device)


def take(pool,ids):
    return {k:v[ids] for k,v in pool.items()}


def update(model,opt,batches,scale):
    model.train()
    for batch in batches:
        opt.zero_grad(set_to_none=True)
        loss=objective(model,batch,scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()


@torch.no_grad()
def score(model,held,labels,scale,reference=None):
    model.eval()
    losses=[]
    for start in range(0,len(labels),64):
        batch=take(held,slice(start,start+64))
        prediction,impulse=model(batch)
        wrench_scale=impulse.new_tensor([.01]*3+[.0005]*3)
        per_step=F.smooth_l1_loss(prediction/scale,batch["target"]/scale,reduction="none").mean(2)
        wrench=F.smooth_l1_loss(impulse/wrench_scale,batch["source_impulse"]/wrench_scale,reduction="none").flatten(1).mean(1)
        event=((impulse[...,:3].norm(dim=-1)>1e-5) !=
               (batch["source_impulse"][...,:3].norm(dim=-1)>1e-5)).float().flatten(1).mean(1)
        losses.append(.5*per_step.mean(1)+.25*wrench+.15*event+.1*per_step[:,-1])
    values=torch.cat(losses)
    group=torch.stack([values[labels==i].mean() for i in range(int(labels.max())+1)])
    return group if reference is None else float((group/reference).mean())


def set_trainable(model,op):
    blocks={"D0_R0":("",),"D1_R1":("contact_head",),
            "D1_R3":("contact_head","edge"),
            "D2_R4":("contact_head","edge","context")}[op]
    for name,p in model.named_parameters():
        p.requires_grad_(any(not block or name.startswith(block+".") for block in blocks))


def clear_moments(opt,p,rows=None):
    state=opt.state.get(p,{})
    for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
        if key in state:
            if rows is None:
                state[key].zero_()
            else:
                state[key][rows]=0


@torch.no_grad()
def destroy(model,opt,op,previous,rng):
    if op.startswith("D1"):
        layer=model.contact_head.output
        # Each horizon has 14 outputs. Perturb geometry or friction channels.
        channels=[0,1,2,3,4,5,6] if op=="D1_R1" else [7,8,9,10,11,12,13]
        available=[14*t+c for t in range(5) for c in channels]
        rows=rng.sample(available,max(1,len(available)//5))
        for p in (layer.weight,layer.bias):
            p[rows]+=torch.randn_like(p[rows])*p.detach().std().clamp_min(1e-5)*.05
            clear_moments(opt,p,rows)
    if op=="D2_R4":
        for name,p in model.edge.named_parameters():
            p.copy_(previous["edge."+name])
            clear_moments(opt,p)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=.0003)


def run(seed,outer,mode,train,held,labels,device):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    scale=torch.tensor(np.repeat([.02,.05,.5,1.,30.,1000.],3),dtype=torch.float32,device=device)
    generator=torch.Generator(device=device).manual_seed(seed)
    # Identical data batches for every arm.
    index=torch.randint(8192,(200+outer*120,64),generator=generator,device=device)
    warm=SourceModel("constrained").to(device)
    opt=optimizer(warm)
    update(warm,opt,(take(train,i) for i in index[:200]),scale)
    reference=score(warm,held,labels,scale).clamp_min(1e-5)
    initial=copy.deepcopy(warm.state_dict())
    initial_opt=copy.deepcopy(opt.state_dict())
    model=SourceModel("constrained").to(device)
    model.load_state_dict(initial)
    opt=optimizer(model)
    opt.load_state_dict(initial_opt)
    weights=np.zeros(len(OPS))
    history=[]
    previous=copy.deepcopy(model.state_dict())
    for turn in range(outer):
        start=time.perf_counter()
        ids=index[200+turn*120:200+(turn+1)*120]
        set_trainable(model,"D0_R0")
        if mode=="global":
            update(model,opt,(take(train,i) for i in ids),scale)
            history.append(dict(turn=turn,score=score(model,held,labels,scale,reference),
                                seconds=time.perf_counter()-start,accepted=True,operator="global"))
            continue
        update(model,opt,(take(train,i) for i in ids[:100]),scale)
        before=score(model,held,labels,scale,reference)
        prob=np.exp((weights-weights.max())/.1)
        prob=.9*prob/prob.sum()+.1/len(OPS)
        choice=(turn%len(OPS) if mode=="cyclic" else
                rng.randrange(len(OPS)) if mode=="random" else
                rng.choices(range(len(OPS)),weights=prob.tolist())[0])
        op=OPS[choice]
        candidate=copy.deepcopy(model)
        candidate_opt=optimizer(candidate)
        candidate_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        set_trainable(candidate,op)
        destroy(candidate,candidate_opt,op,previous,rng)
        update(candidate,candidate_opt,(take(train,i) for i in ids[100:]),scale)
        after=score(candidate,held,labels,scale,reference)
        accepted=bool(np.isfinite(after) and after<before and
                      all(torch.isfinite(p).all().item() for p in candidate.parameters()))
        if accepted:
            previous=copy.deepcopy(model.state_dict())
            model.load_state_dict(candidate.state_dict())
            opt.load_state_dict(candidate_opt.state_dict())
        reward=(before-after)/max(before,1e-8) if accepted else -1.
        weights[choice]=.9*weights[choice]+.1*np.clip(reward,-1,1)
        history.append(dict(turn=turn,operator=op,before=before,after=after,accepted=accepted,
                            score=after if accepted else before,reward=float(reward),
                            probabilities=prob.tolist(),seconds=time.perf_counter()-start))
        print(mode,seed,turn,op,accepted,flush=True)
    set_trainable(model,"D0_R0")
    return model,opt,history


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--outer",type=int,default=6)
    parser.add_argument("--modes",nargs="+",choices=("global","random","cyclic","adaptive"),
                        default=("global","random","cyclic","adaptive"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train,held,labels=data_pool(device)
    for mode in args.modes:
        model,opt,history=run(args.seed,args.outer,mode,train,held,labels,device)
        folder=ROOT/"framework_1/runs"/f"alns_v2_{mode}_seed{args.seed}"
        folder.mkdir(exist_ok=True,parents=True)
        (folder/"alns_history.json").write_text(json.dumps(history,indent=2))
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=args.outer,
                        config={"mode":"constrained","search":mode,"seed":args.seed,
                                "outer":args.outer,"warmup_steps":200,"global_steps":100,
                                "repair_steps":20}),folder/"best.pt")
        torch.save(torch.load(folder/"best.pt",weights_only=False),folder/"last.pt")


if __name__=="__main__":
    main()
