"""Adaptive destroy/repair search over parameter blocks."""
import copy
import random
import time
import torch
from torch.nn import functional as F


def objective(model,batch,scale):
    predicted,impulse=model(batch)
    wrench_scale=impulse.new_tensor([.01]*3+[.0005]*3)
    return (F.smooth_l1_loss(predicted/scale,batch["target"]/scale)
            + .2*F.smooth_l1_loss(impulse/wrench_scale,batch["source_impulse"]/wrench_scale))


class AdaptiveSearch:
    def __init__(self,seed=42,strategy="adaptive"):
        self.strategy=strategy
        self.rng=random.Random(seed)
        self.blocks=("edge","impulses","context","target")
        self.scores=[0.]*len(self.blocks)
        self.history=[]

    def step(self,model,optimizer,repair_batches,score_batches,scale):
        start=time.perf_counter()
        self.blocks=("edge","contact_head","context","target") if hasattr(model,"contact_head") else self.blocks
        probabilities=torch.softmax(torch.tensor(self.scores)/.1,dim=0).tolist()
        probabilities=[.9*p+.1/len(self.blocks) for p in probabilities]
        if self.strategy=="cyclic":
            choice=len(self.history)%len(self.blocks)
        elif self.strategy=="random":
            choice=self.rng.randrange(len(self.blocks))
        else:
            choice=self.rng.choices(range(len(self.blocks)),weights=probabilities)[0]
        block=self.blocks[choice]
        saved_model=copy.deepcopy(model.state_dict())
        saved_optimizer=copy.deepcopy(optimizer.state_dict())

        @torch.no_grad()
        def score():
            was_training=model.training
            model.eval()
            value=sum(float(objective(model,batch,scale)) for batch in score_batches)/len(score_batches)
            model.train(was_training)
            return value

        before=score()
        module=getattr(model,block)
        with torch.no_grad():
            for parameter in module.parameters():
                if parameter.ndim>=2:
                    parameter.add_(torch.randn_like(parameter)*parameter.detach().std().clamp_min(1e-5)*.02)
        model.train()
        for batch in repair_batches:
            optimizer.zero_grad(set_to_none=True)
            loss=objective(model,batch,scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        after=score()
        accepted=bool(torch.isfinite(torch.tensor(after)) and after<before)
        if not accepted:
            model.load_state_dict(saved_model)
            optimizer.load_state_dict(saved_optimizer)
        reward=max(-1.,min(1.,(before-after)/max(before,1e-8))) if accepted else -1.
        self.scores[choice]=.9*self.scores[choice]+.1*reward
        record=dict(block=block,before=before,after=after,accepted=accepted,reward=reward,
                    seconds=time.perf_counter()-start,probabilities=probabilities)
        self.history.append(record)
        return record


