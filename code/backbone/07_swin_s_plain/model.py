"""Isolated adapters; no pretrained download and no implicit CUDA initialization."""
import os,sys,types,ast,importlib.util,functools,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
FORMAL=ROOT/'frozen_formal'
REPO=Path('/home/zyf/Desktop/code/model_compare/segdino-main/dinov3')
def module_file(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
MRFBlock=module_file('protected_mrf_copy',FORMAL/'blocks.py').MRFBlock
def generalized_projection():
 """Exact copied implementation with only embedding width parameterized; audited diff saved."""
 src=(FORMAL/'candidate_projection.py').read_text()
 substitutions=[
  ('from candidate_config import KIND, DEFAULT_STRENGTH',"KIND = 'subpatch'\nDEFAULT_STRENGTH = 0.05"),
  ('def __init__(self, geometry=False):','def __init__(self, geometry=False, embed_dim=384):'),
  ('nn.LayerNorm(384, elementwise_affine=False)','nn.LayerNorm(embed_dim, elementwise_affine=False)'),
  ('nn.Conv2d(384, 24, 1, bias=False)','nn.Conv2d(embed_dim, 24, 1, bias=False)'),
  ('def __init__(self, original, strength=DEFAULT_STRENGTH):','def __init__(self, original, strength=DEFAULT_STRENGTH):\n        embed_dim = original.out_channels\n        if embed_dim % 6: raise ValueError("embed_dim must be divisible by six")'),
  ('!= (3, 384, (16, 16), (8, 8), (4, 4), 1):','!= (3, embed_dim, (16, 16), (8, 8), (4, 4), 1):'),
  ('super().__init__(3, 384, 16, 8, 4,','super().__init__(3, embed_dim, 16, 8, 4,'),
  ("self.conditioner = Conditioner(KIND == 'geometry').to(self.weight)","self.embed_dim = embed_dim\n        self.conditioner = Conditioner(KIND == 'geometry', embed_dim).to(self.weight)"),
  ('reshape(b, 384, height, width)','reshape(b, self.embed_dim, height, width)'),
  ('reshape(b, 4, 6, 64, height, width)','reshape(b, 4, 6, self.embed_dim // 6, height, width)')]
 for old,new in substitutions:
  if old not in src:raise RuntimeError('Protected source changed; missing expected fragment '+old)
  src=src.replace(old,new)
 out=ROOT/'adapters';out.mkdir(exist_ok=True)
 p=out/'candidate_projection_dynamic.py';p.write_text(src)
 return module_file('candidate_projection_dynamic',p).CandidateProjection
CandidateProjection=generalized_projection()
# Keep the formal LGA body byte-for-byte: including its established transposed-reference grid.
src=(FORMAL/'engine.py').read_text();tree=ast.parse(src)
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_enable_deformable')
namespace={'torch':torch,'nn':nn,'_types':types}
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(FORMAL/'engine.py'),'exec'),namespace)
enable_lga=namespace['_enable_deformable']

class Decoder(nn.Module):
 def __init__(self,in_channels,dense,mrf,pyramid=False):
  super().__init__();widths=[96,192,384,768];self.pyramid=pyramid
  self.projects=nn.ModuleList([nn.Conv2d(c,w,1) for c,w in zip(in_channels,widths)])
  self.scratch=nn.Module()
  for i,c in enumerate(widths,1):
   with torch.random.fork_rng(devices=[]):
    torch.manual_seed(19000+i);layer=MRFBlock(c,128) if mrf else nn.Conv2d(c,128,3,padding=1,bias=False)
   setattr(self.scratch,'layer%d_rn'%i,layer)
  self.scratch.output_conv=nn.Conv2d(512,1,1)
  if not pyramid:self.proj=nn.ConvTranspose2d(128,128,2 if dense else 4,stride=2 if dense else 4,bias=False)
 def forward(self,features):
  aligned=[getattr(self.scratch,'layer%d_rn'%(i+1))(self.projects[i](x)) for i,x in enumerate(features)]
  if self.pyramid:paths=[F.interpolate(z,size=(64,64),mode='bilinear',align_corners=True) for z in aligned]
  else:
   first=self.proj(aligned[0]);paths=[first]+[F.interpolate(z,size=first.shape[-2:],mode='bilinear',align_corners=True) for z in aligned[1:]]
  return self.scratch.output_conv(torch.cat(paths,1))

class ColumnModel(nn.Module):
 def __init__(self,name,full,pretrained_path=None):
  super().__init__();self.kind=name;self.full=full
  if name.startswith('dinov3'):
   entry='dinov3_vitb16' if name.endswith('_b') else 'dinov3_vits16'
   kw={'pretrained':bool(pretrained_path)}
   if pretrained_path:kw['weights']=str(pretrained_path)
   self.backbone=torch.hub.load(str(REPO),entry,source='local',**kw)
   self.prefix_count=1+self.backbone.n_storage_tokens
  else:
   import timm
   kw={'pretrained_cfg_overlay':{'file':str(pretrained_path)}} if pretrained_path else {}
   self.backbone=timm.create_model('deit3_small_patch16_224.fb_in1k',pretrained=bool(pretrained_path),num_classes=0,dynamic_img_size=True,**kw)
   self.prefix_count=self.backbone.num_prefix_tokens
  c=self.backbone.embed_dim;self.patch_stride=8 if full else 16
  if full:
   old=self.backbone.patch_embed.proj
   dense=nn.Conv2d(3,c,16,stride=8,padding=4,bias=old.bias is not None);dense.load_state_dict(old.state_dict(),strict=True)
   self.backbone.patch_embed.proj=CandidateProjection(dense,.05)
   self.backbone.patch_embed.patch_size=(8,8)
   if name.startswith('dinov3'):self.backbone.patch_size=8
   # For timm dynamic interpolation keep grid_size=(14,14): that is the stored pos_embed grid.
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(17001);self.head=Decoder([c]*4,full,full)
  self.last_shapes=[]
  if full:
   enable_lga(self,(32,32))
   if name=='deit3_s':
    attn=self.backbone.blocks[11].attn
    assert isinstance(attn.q_norm,nn.Identity) and isinstance(attn.k_norm,nn.Identity)
    assert attn.attn_drop.p==0
    def forward_attention(this,x,attn_mask=None):
     if attn_mask is not None:raise ValueError('Masked DeiT attention not part of this experiment')
     return this.proj_drop(this.proj(this.compute_attention(this.qkv(x))))
    attn.forward=types.MethodType(forward_attention,attn)
 def read_features(self,x):
  if self.kind.startswith('dinov3'):
   f=self.backbone.get_intermediate_layers(x,n=[2,5,8,11]);h,w=x.shape[-2]//self.patch_stride,x.shape[-1]//self.patch_stride
   f=[z.transpose(1,2).reshape(x.shape[0],-1,h,w) for z in f]
  else:
   b=self.backbone;z=b.patch_embed(x);h,w=z.shape[1:3];z=b.norm_pre(b.patch_drop(b._pos_embed(z)));f=[]
   for i,block in enumerate(b.blocks):
    z=block(z)
    if i in [2,5,8,11]:
     token=b.norm(z)[:,self.prefix_count:];assert token.shape[1]==h*w
     f.append(token.transpose(1,2).reshape(x.shape[0],-1,h,w))
  self.last_shapes=[list(z.shape) for z in f];return f
 def forward(self,x):return F.interpolate(self.head(self.read_features(x)),size=x.shape[-2:],mode='bilinear',align_corners=True)

def vmamba_encoder(pretrained_path=None):
 sys.path.insert(0,str(ROOT/'third_party/python_deps'));sys.path.insert(0,str(ROOT/'third_party/VMamba/classification/models'))
 # The pinned file imports an optional Mamba2 implementation even for V2/SS2D.
 # Defer that unused import in this isolated loader; selected V2 functions are unchanged.
 path=ROOT/'third_party/VMamba/classification/models/vmamba.py'
 tree=ast.parse(path.read_text());removed=0;body=[]
 for node in tree.body:
  optional=isinstance(node,ast.Try) and any(isinstance(n,ast.ImportFrom) and n.module=='mamba2.ssd_minimal' for n in ast.walk(node))
  if optional:removed+=1;continue
  body.append(node)
 assert removed==1,'Pinned VMamba source import layout changed'
 spec=importlib.util.spec_from_file_location('vmamba_isolated_v2',path);vmamba=importlib.util.module_from_spec(spec)
 def unused_mamba2(*args,**kwargs):raise NotImplementedError('Only pinned VMambav2/SS2D is enabled, not Mamba2/m0')
 vmamba.selective_scan_chunk_fn=unused_mamba2
 sys.modules[spec.name]=vmamba
 exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),vmamba.__dict__)
 import csm_triton
 native_scan,native_merge=vmamba.cross_scan_fn,vmamba.cross_merge_fn
 def cpu_safe_scan(x,in_channel_first=True,out_channel_first=True,one_by_one=False,scans=0,force_torch=False):
  if not x.is_cuda:return csm_triton.CrossScanF.apply(x,in_channel_first,out_channel_first,one_by_one,scans)
  return native_scan(x,in_channel_first,out_channel_first,one_by_one,scans,force_torch)
 def cpu_safe_merge(x,in_channel_first=True,out_channel_first=True,one_by_one=False,scans=0,force_torch=False):
  if not x.is_cuda:return csm_triton.CrossMergeF.apply(x,in_channel_first,out_channel_first,one_by_one,scans)
  return native_merge(x,in_channel_first,out_channel_first,one_by_one,scans,force_torch)
 vmamba.cross_scan_fn=cpu_safe_scan;vmamba.cross_merge_fn=cpu_safe_merge
 from scan_cpu_n1 import selective_scan_cpu
 native_selective=vmamba.selective_scan_fn
 def device_selective(u,delta,A,B,C,D=None,delta_bias=None,delta_softplus=True,oflex=True,backend=None):
  if not u.is_cuda and A.shape[1]==1:return selective_scan_cpu(u,delta,A,B,C,D,delta_bias,delta_softplus,oflex)
  return native_selective(u,delta,A,B,C,D,delta_bias,delta_softplus,oflex,backend=backend)
 vmamba.selective_scan_fn=device_selective
 enc=vmamba.Backbone_VSSM(out_indices=(0,1,2,3),pretrained=None,norm_layer='ln2d',depths=[2,2,15,2],dims=96,
  ssm_d_state=1,ssm_ratio=2.0,ssm_dt_rank='auto',ssm_conv=3,ssm_conv_bias=False,forward_type='v05_noz',
  mlp_ratio=4.0,downsample_version='v3',patchembed_version='v2',drop_path_rate=.3)
 if pretrained_path:
  obj=torch.load(pretrained_path,map_location='cpu',weights_only=False);state=obj['model']
  result=enc.load_state_dict(state,strict=False)
  missing=[k for k in result.missing_keys if not k.startswith('outnorm')]
  unexpected=[k for k in result.unexpected_keys if not k.startswith('classifier.')]
  if missing or unexpected:raise RuntimeError({'VMamba_pretrained_missing':missing,'unexpected':unexpected})
  enc.pretrained_load_audit={'source':str(pretrained_path),'new_output_norms':result.missing_keys,'discarded_classifier':result.unexpected_keys}
 # Official CPU mathematical backend. No CUDA kernel substitutes and no source edits.
 for block in enc.modules():
  if isinstance(block,vmamba.SS2D):
   native_core=block.forward_core
   def device_core(x,_native=native_core,**kw):
    if not x.is_cuda:kw.update(selective_scan_backend='torch',scan_force_torch=True)
    return _native(x,**kw)
   block.forward_core=device_core
 return enc

class PyramidModel(nn.Module):
 def __init__(self,name,mrf,pretrained_path=None):
  super().__init__();self.kind=name;self.channels=[96,192,384,768];self.last_shapes=[]
  if name=='vmamba_s':self.backbone=vmamba_encoder(pretrained_path)
  else:
   import timm
   key={'convnext_s':'convnext_small.fb_in1k','swin_s':'swin_small_patch4_window7_224.ms_in1k'}[name]
   extra={'img_size':256} if name=='swin_s' else {}
   if pretrained_path:extra['pretrained_cfg_overlay']={'file':str(pretrained_path)}
   self.backbone=timm.create_model(key,pretrained=bool(pretrained_path),features_only=True,out_indices=(0,1,2,3),**extra)
   assert self.backbone.feature_info.channels()==self.channels
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(17001);self.head=Decoder(self.channels,False,mrf,pyramid=True)
 def read_features(self,x):
  f=self.backbone(x);maps=[]
  for z,c in zip(f,self.channels):
   if z.shape[1]!=c:
    assert z.shape[-1]==c;z=z.permute(0,3,1,2).contiguous()
   maps.append(z)
  self.last_shapes=[list(z.shape) for z in maps];return maps
 def forward(self,x):return F.interpolate(self.head(self.read_features(x)),size=x.shape[-2:],mode='bilinear',align_corners=True)

NAMES=['dinov3_s','dinov3_b','deit3_s','convnext_s','swin_s','vmamba_s']
def build(name,enhanced=False,seed=42,pretrained_path=None,require_pretrained=False):
 if require_pretrained and not pretrained_path:raise FileNotFoundError('Explicit local pretrained path required; random-init training is forbidden')
 if pretrained_path and not Path(pretrained_path).is_file():raise FileNotFoundError(pretrained_path)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(seed)
  return ColumnModel(name,enhanced,pretrained_path) if name in NAMES[:3] else PyramidModel(name,enhanced,pretrained_path)
