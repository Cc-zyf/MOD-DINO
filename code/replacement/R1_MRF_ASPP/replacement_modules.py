
import types
import torch
from torch import nn
from torch.nn import functional as F

def unit(cin, cout, kernel=1, dilation=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=dilation*(kernel//2),
        dilation=dilation, bias=False), nn.GroupNorm(8, cout), nn.GELU())

class ASPPAlignment(nn.Module):
    """Adapted ASPP: 128-wide input projection; 5x32 branches; residual fusion.
    Rates 1/2/3 suit the 32x32 decoder grid. This is not an official DeepLab head.
    """
    def __init__(self, cin):
        super().__init__()
        self.proj = nn.Conv2d(cin, 128, 1, bias=False)
        self.branches = nn.ModuleList([unit(128,32)] +
            [unit(128,32,3,d) for d in (1,2,3)])
        self.pool = unit(128,32)
        self.fuse = unit(160,128)
    def forward(self,x):
        p=self.proj(x)
        ys=[b(p) for b in self.branches]
        ys.append(F.interpolate(self.pool(p.mean((2,3),keepdim=True)),
            size=p.shape[-2:],mode='bilinear',align_corners=True))
        return p+self.fuse(torch.cat(ys,1))

class RFBAlignment(nn.Module):
    """Adapted RFB, 4x32 branches, asymmetric kernels plus dilated convolution."""
    def __init__(self,cin):
        super().__init__()
        self.proj=nn.Conv2d(cin,128,1,bias=False)
        self.branches=nn.ModuleList([unit(128,32)])
        for k,d in ((3,1),(3,3),(5,5)):
            self.branches.append(nn.Sequential(unit(128,32),
                nn.Conv2d(32,32,(1,k),padding=(0,k//2),bias=False),
                nn.GroupNorm(8,32),nn.GELU(),
                nn.Conv2d(32,32,(k,1),padding=(k//2,0),bias=False),
                nn.GroupNorm(8,32),nn.GELU(),unit(32,32,3,d)))
        self.fuse=unit(128,128)
    def forward(self,x):
        p=self.proj(x)
        return p+self.fuse(torch.cat([b(p) for b in self.branches],1))

class ConvStem(nn.Module):
    """3->48->96->192 stride-2 stages, 1x1->384; 256->32 grid.
    Randomly initialized. No claim of pretrained entrance equivalence.
    """
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv2d(3,48,3,2,1,bias=False),nn.GroupNorm(8,48),nn.GELU(),
            nn.Conv2d(48,96,3,2,1,bias=False),nn.GroupNorm(8,96),nn.GELU(),
            nn.Conv2d(96,192,3,2,1,bias=False),nn.GroupNorm(8,192),nn.GELU(),
            nn.Conv2d(192,384,1,bias=True))
    def forward(self,x): return self.layers(x)

class CBAMValue(nn.Module):
    def __init__(self,c=384):
        super().__init__()
        self.channel=nn.Sequential(nn.Conv2d(c,c//16,1,bias=False),nn.ReLU(),
                                   nn.Conv2d(c//16,c,1,bias=False))
        self.spatial=nn.Conv2d(2,1,7,padding=3,bias=False)
    def forward(self,x):
        gate=(self.channel(x.mean((2,3),keepdim=True))+
              self.channel(x.amax((2,3),keepdim=True))).sigmoid()
        y=x*gate
        return y*self.spatial(torch.cat((y.mean(1,keepdim=True),
                                        y.amax(1,keepdim=True)),1)).sigmoid()

def enable_cbam(model,hw,block_idx=11,**unused):
    h,w=hw; n=h*w
    att=model.backbone.blocks[block_idx].attn
    c=att.qkv.in_features
    model.replacement_cbam=CBAMValue(c)
    model.deform_zero_proj=nn.Linear(c,c)
    nn.init.zeros_(model.deform_zero_proj.weight)
    nn.init.zeros_(model.deform_zero_proj.bias)
    # Plain closure references, never register model/backbone as submodules again.
    local,proj=model.replacement_cbam,model.deform_zero_proj
    def compute(self,qkv,attn_bias=None,rope=None):
        if attn_bias is not None: raise ValueError('Unsupported attention bias')
        b,N,_=qkv.shape
        q,k,v=[z.transpose(1,2) for z in qkv.reshape(b,N,3,self.num_heads,
                 c//self.num_heads).unbind(2)]
        if rope is not None: q,k=self.apply_rope(q,k,rope)
        x=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,N,c)
        grid=v.transpose(1,2).reshape(b,N,c)[:,-n:].transpose(1,2).reshape(b,c,h,w)
        delta=proj(local(grid).flatten(2).transpose(1,2))
        return torch.cat((x[:,:-n],x[:,-n:]+delta),1)
    att.compute_attention=types.MethodType(compute,att)
    model.deform_state={'hw':hw,'n_patch':n,'replacement':'CBAM-based V residual'}
    return model.deform_state

def apply_replacement(model,kind):
    with torch.random.fork_rng(devices=[]):
        if kind in ('aspp','rfb'):
            cls=ASPPAlignment if kind=='aspp' else RFBAlignment
            for i,cin in enumerate((96,192,384,768),1):
                setattr(model.head.scratch,'layer%d_rn'%i,cls(cin))
        elif kind=='stem':
            model.backbone.patch_embed.proj=ConvStem()
        elif kind!='cbam': raise ValueError(kind)
    return model
