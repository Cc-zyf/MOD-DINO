"""Exact N=1 CPU scan and analytical adjoint for static acceptance only.

Official Python-loop reference has costly slice gradients at L=4096. This CPU
implementation evaluates the same recurrence and is checked independently against
that reference. CUDA models always keep the original official backend.
"""
import torch
from torch.nn import functional as F

@torch.jit.script
def recurrence(a,b):
 h=torch.zeros_like(a[:,:,:,0]);states=torch.empty_like(a)
 for t in range(a.shape[-1]):
  h=a[:,:,:,t]*h+b[:,:,:,t];states[:,:,:,t]=h
 return states

@torch.jit.script
def adjoint(a,driving):
 carry=torch.zeros_like(a[:,:,:,0]);dh=torch.empty_like(a)
 for j in range(a.shape[-1]):
  t=a.shape[-1]-1-j;g=driving[:,:,:,t]+carry;dh[:,:,:,t]=g;carry=g*a[:,:,:,t]
 return dh

class ScanN1(torch.autograd.Function):
 @staticmethod
 def forward(ctx,u,delta,A,B,C,D,bias,softplus):
  assert u.device.type=='cpu' and A.shape[1]==1 and B.shape[2]==1
  batch,k,_,length=B.shape;width=u.shape[1]//k
  uv=u.float().reshape(batch,k,width,length);raw=delta.float().reshape_as(uv)
  if bias is not None:raw=raw+bias.float().reshape(1,k,width,1)
  dt=F.softplus(raw) if softplus else raw
  aa=A.float().reshape(1,k,width,1);bv=B.float().squeeze(2).unsqueeze(2);cv=C.float().squeeze(2).unsqueeze(2)
  a=(dt*aa).exp();h=recurrence(a,dt*bv*uv);out=h*cv
  if D is not None:out=out+uv*D.float().reshape(1,k,width,1)
  ctx.save_for_backward(uv,raw,dt,aa,bv,cv,a,h,D if D is not None else u.new_empty(0))
  ctx.softplus=softplus;ctx.has_bias=bias is not None;ctx.input_dtype=u.dtype
  return out.flatten(1,2)
 @staticmethod
 def backward(ctx,grad):
  u,raw,dt,A,B,C,a,h,D=ctx.saved_tensors;gy=grad.float().reshape_as(u)
  dh=adjoint(a,gy*C);prev=torch.cat((torch.zeros_like(h[:,:,:,:1]),h[:,:,:,:-1]),-1)
  du=dh*dt*B
  if D.numel():du=du+gy*D.reshape(1,u.shape[1],u.shape[2],1)
  ddt=dh*(prev*a*A+B*u)
  dA=(dh*prev*a*dt).sum((0,3)).reshape(-1,1)
  dB=(dh*dt*u).sum(2).unsqueeze(2);dC=(gy*h).sum(2).unsqueeze(2)
  dD=(gy*u).sum((0,3)).flatten() if D.numel() else None
  dr=ddt*raw.sigmoid() if ctx.softplus else ddt
  db=dr.sum((0,3)).flatten() if ctx.has_bias else None
  return du.flatten(1,2),dr.flatten(1,2),dA,dB,dC,dD,db,None

def selective_scan_cpu(u,delta,A,B,C,D=None,delta_bias=None,delta_softplus=True,oflex=True,*args,**kwargs):
 return ScanN1.apply(u,delta,A,B,C,D,delta_bias,delta_softplus)

def verify(reference):
 results=[];torch.manual_seed(123)
 for length in [7,13,23]:
  for softplus in [False,True]:
   batch,k,width=2,4,3
   inputs=[torch.randn(batch,k*width,length)*.1,torch.rand(batch,k*width,length)*.1,-torch.rand(k*width,1),
    torch.randn(batch,k,1,length),torch.randn(batch,k,1,length),torch.randn(k*width),torch.rand(k*width)]
   aa=[x.detach().clone().requires_grad_() for x in inputs];bb=[x.detach().clone().requires_grad_() for x in inputs]
   ya=reference(*aa,softplus,True);yb=selective_scan_cpu(*bb,softplus,True);seed=torch.randn_like(ya)
   ga=torch.autograd.grad((ya*seed).sum(),aa);gb=torch.autograd.grad((yb*seed).sum(),bb)
   forward=float((ya-yb).abs().max());backward=max(float((x-y).abs().max()) for x,y in zip(ga,gb))
   assert torch.allclose(ya,yb,atol=2e-6,rtol=2e-5)
   assert all(torch.allclose(x,y,atol=3e-5,rtol=3e-4) for x,y in zip(ga,gb)),backward
   results.append({'L':length,'softplus':softplus,'max_forward_error':forward,'max_gradient_error':backward})
 return results
