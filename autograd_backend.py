from __future__ import annotations
import torch, numpy as np

def part(y,x,axis):return torch.autograd.grad(y,x,torch.ones_like(y),create_graph=True,retain_graph=True)[0][:,axis]
def derivs(q,xy):
 dx=part(q,xy,0);dy=part(q,xy,1);dxx=part(dx,xy,0);dxy=part(dx,xy,1);dyy=part(dy,xy,1);dxxx=part(dxx,xy,0);dxxy=part(dxx,xy,1);dxyy=part(dxy,xy,1);dyyy=part(dyy,xy,1);dxxxx=part(dxxx,xy,0);dxxyy=part(dxxy,xy,1);dyyyy=part(dyyy,xy,1)
 return {'dx':dx,'dy':dy,'dxx':dxx,'dxy':dxy,'dyy':dyy,'dxxx':dxxx,'dxxy':dxxy,'dxyy':dxyy,'dyyy':dyyy,'biharmonic':dxxxx+2*dxxyy+dyyyy}
def pde(qr,qi,dr,di,omega,p,interior,plate):
 r=torch.as_tensor(interior,device=qr.device,dtype=torch.long);K=plate.D*plate.w_scale/plate.p_scale;M=plate.m*omega**2*plate.w_scale/plate.p_scale;f=p[r]/plate.p_scale;return K*dr['biharmonic'][r]-plate.eta*K*di['biharmonic'][r]-M*qr[r]-f,K*di['biharmonic'][r]+plate.eta*K*dr['biharmonic'][r]-M*qi[r]
def boundary(qr,qi,dr,di,cloud,plate):
 from .boundary import _rows_for_edge
 L=plate.L;nu=plate.nu;out=[]
 for edge in cloud.boundary:
  rows,n,t=_rows_for_edge(cloud,edge)
  if len(rows)==0:continue
  r=torch.as_tensor(rows,device=qr.device,dtype=torch.long);nx=torch.as_tensor(n[:,0],device=qr.device,dtype=qr.dtype);ny=torch.as_tensor(n[:,1],device=qr.device,dtype=qr.dtype);tx=torch.as_tensor(t[:,0],device=qr.device,dtype=qr.dtype);ty=torch.as_tensor(t[:,1],device=qr.device,dtype=qr.dtype);bc=cloud.bc[edge]
  for q,d in ((qr,dr),(qi,di)):
   if bc in ('clamped','simply_supported'):out.append(q[r])
   if bc=='clamped':out.append(L*(nx*d['dx'][r]+ny*d['dy'][r]));continue
   qnn=nx**2*d['dxx'][r]+2*nx*ny*d['dxy'][r]+ny**2*d['dyy'][r];qss=tx**2*d['dxx'][r]+2*tx*ty*d['dxy'][r]+ty**2*d['dyy'][r];out.append(L**2*(qnn+nu*qss))
   if bc=='free':
    qnnn=nx**3*d['dxxx'][r]+3*nx**2*ny*d['dxxy'][r]+3*nx*ny**2*d['dxyy'][r]+ny**3*d['dyyy'][r];qnss=nx*tx**2*d['dxxx'][r]+(2*nx*tx*ty+ny*tx**2)*d['dxxy'][r]+(nx*ty**2+2*ny*tx*ty)*d['dxyy'][r]+ny*ty**2*d['dyyy'][r];out.append(L**3*(qnnn+(2-nu)*qnss))
 return out
