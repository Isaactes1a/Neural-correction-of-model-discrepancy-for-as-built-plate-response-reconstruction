from __future__ import annotations
import numpy as np, math

def navier_square(xy,f,plate,Lx,Ly,p,max_index=19):
 x=xy[:,0];y=xy[:,1];w=2*np.pi*f;out=np.zeros(len(x),complex)
 for m in range(1,max_index+1,2):
  for n in range(1,max_index+1,2):
   k2=(m*np.pi/Lx)**2+(n*np.pi/Ly)**2;pmn=16*p/(m*n*np.pi**2);den=plate.D*(1+1j*plate.eta)*k2**2-plate.m*w*w;out+=pmn/den*np.sin(m*np.pi*x/Lx)*np.sin(n*np.pi*y/Ly)
 return out


def navier_square_load(xy,f,plate,Lx,Ly,load_spec=None,max_index=19,quad_order=96):
 """Damped Navier solution for uniform or separable Gaussian pressure."""
 spec=load_spec or {'type':'uniform','amplitude':1.0}
 if spec.get('type','uniform')=='uniform':
  return navier_square(xy,f,plate,Lx,Ly,float(spec.get('amplitude',1.0))*plate.pressure,max_index)
 if spec.get('type')!='gaussian': raise ValueError(spec.get('type'))
 x=xy[:,0];y=xy[:,1];omega=2*np.pi*f;out=np.zeros(len(x),complex)
 nodes,weights=np.polynomial.legendre.leggauss(int(quad_order))
 xq=.5*Lx*(nodes+1);wx=.5*Lx*weights
 yq=.5*Ly*(nodes+1);wy=.5*Ly*weights
 x0=float(spec.get('x0',.31));y0=float(spec.get('y0',.43));sigma=float(spec.get('sigma',.12))
 amp=float(spec.get('amplitude',1.0))*plate.pressure
 gx=np.exp(-.5*((xq-x0)/sigma)**2);gy=np.exp(-.5*((yq-y0)/sigma)**2)
 for m in range(1,max_index+1):
  ix=np.sum(wx*gx*np.sin(m*np.pi*xq/Lx))
  for n in range(1,max_index+1):
   iy=np.sum(wy*gy*np.sin(n*np.pi*yq/Ly))
   pmn=4*amp*ix*iy/(Lx*Ly)
   if abs(pmn)<1e-18: continue
   k2=(m*np.pi/Lx)**2+(n*np.pi/Ly)**2
   den=plate.D*(1+1j*plate.eta)*k2**2-plate.m*omega**2
   out+=pmn/den*np.sin(m*np.pi*x/Lx)*np.sin(n*np.pi*y/Ly)
 return out
def square_modes(plate,Lx,Ly,max_index=7):
 rows=[]
 for m in range(1,max_index+1):
  for n in range(1,max_index+1):
   k2=(m*np.pi/Lx)**2+(n*np.pi/Ly)**2;f=math.sqrt(plate.D/plate.m)*k2/(2*np.pi);rows.append((m,n,f,(m%2==1 and n%2==1)))
 return sorted(rows,key=lambda x:x[2])
