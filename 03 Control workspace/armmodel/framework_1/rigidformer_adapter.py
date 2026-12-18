"""Adapt the authors' RigidFormer decoder, anchor pooling and rigid projection."""
import importlib.util
import sys
import types
import torch
from torch import nn
from torch.nn import functional as F
from framework_1.oracle import ROOT


def load_components():
    root=ROOT/"framework_1/vendor/rigidformer_authors"
    if not root.exists():
        raise RuntimeError("Run python -m framework_1.fetch_rigidformer first")
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    if "flash_attn" not in sys.modules and importlib.util.find_spec("flash_attn") is None:
        # PyTorch SDPA provides the same attention operation on Windows.
        module=types.ModuleType("flash_attn")
        def flash_attn_func(q,k,v,dropout_p=0.,softmax_scale=None,**kwargs):
            result=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),
                v.transpose(1,2),dropout_p=dropout_p,scale=softmax_scale)
            return result.transpose(1,2)
        module.flash_attn_func=flash_attn_func
        sys.modules["flash_attn"]=module
    from src.models.decoder import BidirectionalDecoder
    from src.models.anchor_vertex_pooling import AnchorVertexPooling
    from src.models.transform_layer import TransformLayer
    return BidirectionalDecoder,AnchorVertexPooling,TransformLayer


class RigidFormerAdapter(nn.Module):
    def __init__(self,width=96):
        super().__init__()
        Decoder,Pooling,Projection=load_components()
        self.target=nn.GRU(19,width,batch_first=True)
        self.finger=nn.GRU(11,width,batch_first=True)
        self.environment=nn.GRU(13,width,batch_first=True)
        self.vertex=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width))
        self.pool=Pooling(vertex_dim=width,output_dim=width,init_sigma=.04)
        self.decoder=Decoder(state_dim=width,num_layers=3,num_heads=2,dropout=0.,
            return_all_layers=False,num_register_tokens=0,objects_self_attention=True,
            state_update_enabled=False,use_rope=True)
        self.project=Projection()
        self.output=nn.Linear(width,5*(4*3+12))
        nn.init.normal_(self.output.weight,std=.002)
        nn.init.zeros_(self.output.bias)
        anchors=torch.tensor([[.03,.05,.07],[.03,-.05,-.07],
                              [-.03,.05,-.07],[-.03,-.05,.07]])
        self.register_buffer("anchors",anchors)
        self.register_buffer("anchor_inverse",torch.linalg.inv(anchors.T@anchors))

    def forward(self,sample):
        from src.models.physformer_rope import rope_memo_reset
        rope_memo_reset()
        history=sample["object_history"].clamp(-20,20)
        _,target=self.target(history)
        points=sample["object_points"]
        vertices=self.vertex(points*10)
        anchors=self.anchors.expand(len(points),-1,-1)
        pooled=self.pool(vertices,points,anchors,torch.ones(points.shape[:2],device=points.device,dtype=torch.bool))
        target=target[0]+pooled.mean(1)
        grippers=sample["gripper_history"]
        b,t,n,_=grippers.shape
        tips=grippers[...,:6].reshape(b,t,n,2,3)
        attrs=grippers[...,10:18].unsqueeze(3).expand(-1,-1,-1,2,-1)
        fingers=torch.cat((tips*10,attrs),dim=-1).flatten(2,3).transpose(1,2).flatten(0,1)
        _,f=self.finger(fingers.clamp(-20,20))
        f=f[0].reshape(b,2*n,-1)
        _,env=self.environment(sample["environment_history"].clamp(-20,20))
        tokens=torch.cat((target[:,None],f,env[0][:,None]),dim=1)
        pos=torch.cat((torch.zeros(b,1,3,device=points.device),tips[:,-1].reshape(b,2*n,3),
                       sample["environment_history"][:,-1,None,:3]),dim=1)
        valid=torch.cat((torch.ones(b,1,device=points.device,dtype=torch.bool),
            sample["gripper_present"][:,-1].bool().repeat_interleave(2,dim=1),
            sample["environment_present"][:,-1,None].bool()),dim=1)
        mask=torch.zeros(b,1,1,valid.shape[1],device=points.device).masked_fill(~valid[:,None,None],float("-inf"))
        _,features=self.decoder(None,tokens,obj_anchor_pos=pos,mask=mask)
        raw=self.output(features[:,0]).reshape(b,5,24)
        reference=anchors[:,None].expand(-1,5,-1,-1).reshape(b*5,4,3)
        proposed=reference+.02*raw[:,:,:12].reshape(b*5,4,3)
        projected=self.project(reference,proposed)
        center=projected.mean(1)
        rotation=(projected-center[:,None]).transpose(1,2)@reference@self.anchor_inverse
        vector=torch.stack((rotation[:,2,1]-rotation[:,1,2],rotation[:,0,2]-rotation[:,2,0],
                            rotation[:,1,0]-rotation[:,0,1]),dim=-1)/2
        angle=torch.atan2(vector.norm(dim=-1),(rotation.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2)
        vector=vector/torch.sinc(angle/torch.pi).clamp_min(1e-5)[:,None]
        pose=torch.cat((center,vector),dim=-1).reshape(b,5,6)
        scale=raw.new_tensor([.5]*3+[1.]*3+[30.]*3+[1000.]*3)
        return torch.cat((pose,raw[:,:,12:]*scale),dim=-1)
