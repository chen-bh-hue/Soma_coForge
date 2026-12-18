"""Source-conditioned graph and differentiable rigid-body integration."""
import torch
from torch import nn
from framework_1.physics import rotation_increment


class SourceModel(nn.Module):
    def __init__(self, mode="physical", width=96):
        super().__init__()
        self.mode = mode
        self.points = nn.Sequential(nn.Linear(3,48),nn.GELU(),nn.Linear(48,width))
        self.target = nn.GRU(19,width,batch_first=True)
        self.fingers = nn.GRU(11,width,batch_first=True)
        self.environment = nn.GRU(13,width,batch_first=True)
        self.edge = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,width))
        self.context = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,width))
        self.impulses = nn.Linear(2*width,5*6)
        self.direct = nn.Linear(width,5*18)
        if mode == "identified":
            self.properties = nn.Linear(width,7)
        if mode == "action":
            self.plan = nn.Sequential(nn.Linear(5*2*11,width),nn.GELU(),nn.Linear(width,width))
        if mode in ("constrained","coupled","closed_loop","contact_supervised"):
            from framework_1.contact_head import ContactHead
            self.contact_head = ContactHead(width)
            self.contact_head.capture_logits = mode in ("contact_supervised","closed_loop")
        if mode == "closed_loop":
            self.feedback = nn.GRUCell(18,width)
            with torch.no_grad():
                self.contact_head.output.bias.view(5,14)[:,6].fill_(-2.)

    def forward(self, sample):
        _, target = self.target(sample["object_history"].clamp(-20,20))
        state = target[0] + self.points(sample["object_points"]*10).amax(dim=1)
        grippers = sample["gripper_history"]
        batch, steps, count, _ = grippers.shape
        tips = grippers[..., :6].reshape(batch,steps,count,2,3)*10
        attributes = grippers[...,10:18].unsqueeze(3).expand(-1,-1,-1,2,-1)
        fingers = torch.cat((tips,attributes),dim=-1).flatten(2,3).transpose(1,2).flatten(0,1)
        _, finger_features = self.fingers(fingers.clamp(-20,20))
        _, env = self.environment(sample["environment_history"].clamp(-20,20))
        env = env[0] + self.points(sample["environment_points"]*10).amax(dim=1)*sample["environment_point_mask"][:,None]
        sources = torch.cat((finger_features[0].reshape(batch,2*count,-1),env[:,None]),dim=1)
        mask = torch.cat((sample["gripper_present"][:,-1].repeat_interleave(2,dim=-1),
                          sample["environment_present"][:,-1,None]),dim=1)
        messages = self.edge(torch.cat((state[:,None].expand_as(sources),sources),dim=-1))
        pooled = (messages*mask[...,None]).sum(dim=1)
        context = self.context(torch.cat((state,pooled),dim=-1))
        if self.mode == "identified":
            raw_properties = self.properties(context)
            mass = .1*torch.nn.functional.softplus(raw_properties[:,:1])+1e-4
            values = raw_properties[:,1:]
            a,b,c,d,e,f = values.unbind(-1)
            zero = torch.zeros_like(a)
            factor = torch.stack((torch.nn.functional.softplus(a),zero,zero,
                                  b,torch.nn.functional.softplus(c),zero,
                                  d,e,torch.nn.functional.softplus(f)),dim=-1).reshape(-1,3,3)*.01
            second = factor@factor.transpose(-1,-2)+1e-8*torch.eye(3,device=factor.device)
            inertia = second.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]*torch.eye(3,device=factor.device)-second
            if "measured_history_rotation" in sample:
                from framework_1.property_encoder import identify_properties
                measured_mass, measured_inertia, observable = identify_properties(
                    sample["measured_history_rotation"], sample["measured_history_velocity"],
                    sample["measured_history_impulse"], sample["measured_history_angular_impulse"])
                mass = torch.where(observable[:,None],measured_mass,mass)
                inertia = torch.where(observable[:,None,None],measured_inertia,inertia)
            self.estimated_properties = (mass,inertia)
            sample = {**sample,"mass":mass,"inertia":inertia}
        if self.mode == "action":
            context = context + self.plan(sample["plan"].reshape(batch,-1))
        if self.mode == "closed_loop":
            scale=context.new_tensor([.02]*3+[.05]*3+[.5]*3+[1.]*3+[30.]*3+[1000.]*3)
            impulses=[]
            logits=[]
            for step in range(5):
                features=torch.cat((context[:,None].expand_as(messages),messages),dim=-1)
                current=self.contact_head(features)[:,:,step]*mask[...,None]
                logits.append(self.contact_head.contact_logits[:,:,step])
                impulses.append(current)
                states=self.rollout(sample,torch.stack(impulses,dim=1))
                context=self.feedback((states[:,-1]/scale).clamp(-20,20),context)
            self.last_gate_logits=torch.stack(logits,dim=1)
            return states,torch.stack(impulses,dim=1)
        if self.mode == "coupled":
            from framework_1.contact_solver import correct
            features = torch.cat((context[:,None].expand_as(messages),messages),dim=-1)
            wrench, normal, arm, mu = self.contact_head(features,return_geometry=True)
            history = sample["object_history"][:,-1]
            boundary = torch.cat((grippers[:,-1,:,12:15].repeat_interleave(2,dim=1),
                                  sample["environment_history"][:,-1,None,7:10]),dim=1)
            results = []
            for step in range(5):
                active = mask[...,None]
                initial = wrench[:,:,step,:3]*active
                fixed = correct(initial,normal[:,:,step],arm[:,:,step],mu[:,:,step],
                                history[:,7:10],history[:,10:13],boundary,sample["mass"],sample["inertia"],active)
                fixed = fixed*active
                local = wrench[:,:,step,3:]-torch.cross(arm[:,:,step],wrench[:,:,step,:3],dim=-1)
                results.append(torch.cat((fixed,torch.cross(arm[:,:,step],fixed,dim=-1)+local*active),dim=-1))
            impulse = torch.stack(results,dim=1)
            return self.rollout(sample,impulse), impulse
        if self.mode in ("constrained","contact_supervised"):
            features = torch.cat((context[:,None].expand_as(messages),messages),dim=-1)
            impulse = self.contact_head(features)*mask[...,None,None]
            impulse = impulse.transpose(1,2)
            return self.rollout(sample,impulse), impulse
        raw = self.impulses(torch.cat((context[:,None].expand_as(messages),messages),dim=-1))
        scale = raw.new_tensor([.01]*3+[.0005]*3)
        impulse = (raw.reshape(batch,5,5,6)*scale*mask[...,None,None]).transpose(1,2)
        if self.mode == "direct":
            return self.direct(context).reshape(batch,5,18), impulse
        if self.mode == "residual":
            baseline = self.rollout(sample,torch.zeros_like(impulse))
            scale = baseline.new_tensor([.02]*3+[.05]*3+[.5]*3+[1.]*3+[30.]*3+[1000.]*3)
            return baseline+self.direct(context).reshape(batch,5,18)*scale, impulse
        return self.rollout(sample,impulse), impulse

    def rollout(self, sample, sources):
        history = sample["object_history"][:,-1]
        velocity, omega = history[:,7:10], history[:,10:13]
        acceleration = history[:,13:19]
        mass = sample["mass"]
        inertia = sample["inertia"]
        identity = torch.eye(3,device=mass.device).expand(len(mass),3,3)
        rotation = identity
        position = torch.zeros_like(velocity)
        momentum = (inertia@omega[...,None])[...,0]
        gravity = sample["gravity"]
        states = []
        previous_v, previous_w = velocity, omega
        for step in range(sources.shape[1]):
            wrench = sources[:,step].sum(dim=1)
            impulse, angular = wrench[:,:3],wrench[:,3:]
            position = position + .005*velocity + .5*.005**2*gravity + .0025*impulse/mass
            velocity = velocity + .005*gravity + impulse/mass
            next_momentum = momentum+angular
            world = rotation@inertia@rotation.transpose(-1,-2)
            mid = torch.linalg.solve(world,((momentum+next_momentum)/2)[...,None])[...,0]
            rotation = rotation_increment(.005*mid)@rotation
            world = rotation@inertia@rotation.transpose(-1,-2)
            omega = torch.linalg.solve(world,next_momentum[...,None])[...,0]
            # Log map near identity for the short prediction horizon.
            vector = torch.stack((rotation[:,2,1]-rotation[:,1,2],rotation[:,0,2]-rotation[:,2,0],
                                  rotation[:,1,0]-rotation[:,0,1]),dim=-1)/2
            angle = torch.atan2(vector.norm(dim=-1), (rotation.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2)
            rotvec = vector / torch.sinc(angle/torch.pi).clamp_min(1e-5)[:,None]
            states.append(torch.cat((position,rotvec,velocity-history[:,7:10],omega-history[:,10:13],
                                     (velocity-previous_v)/.005-acceleration[:,:3],
                                     (omega-previous_w)/.005-acceleration[:,3:]),dim=-1))
            previous_v, previous_w = velocity,omega
            momentum = next_momentum
        return torch.stack(states,dim=1)
