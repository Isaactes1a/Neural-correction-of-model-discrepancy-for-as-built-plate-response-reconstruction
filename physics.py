from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

@dataclass
class Plate:
    E:float; rho:float; nu:float; h:float; eta:float; pressure:float; L:float
    @property
    def D(self): return self.E*self.h**3/(12*(1-self.nu**2))
    @property
    def m(self): return self.rho*self.h
    @property
    def c_f(self): return math.sqrt(self.D/self.m)
    @property
    def w_scale(self): return max(abs(self.pressure),1.0)*self.L**4/self.D
    @property
    def p_scale(self): return max(abs(self.pressure),1.0)

def build(cfg,cloud):
    m=cfg['material']; return Plate(float(m['E']),float(m['rho']),float(m['nu']),float(m['h']),float(m['eta_s']),float(m['pressure_pa']),cloud.characteristic_length)

def load_numpy(xy,spec,base_pressure):
    kind=spec.get('type','uniform'); amp=float(spec.get('amplitude',1.0))*base_pressure
    if kind=='uniform': return np.full(len(xy),amp)
    if kind=='gaussian':
        x0=float(spec.get('x0',0.31)); y0=float(spec.get('y0',0.43)); s=float(spec.get('sigma',0.12)); r2=(xy[:,0]-x0)**2+(xy[:,1]-y0)**2; return amp*np.exp(-r2/(2*s*s))
    raise ValueError(kind)

def rbffd_pde(qr,qi,omega,p,tops,interior,plate:Plate):
    br=tops.apply('biharmonic',qr,interior); bi=tops.apply('biharmonic',qi,interior)
    K=plate.D*plate.w_scale/plate.p_scale; M=plate.m*omega**2*plate.w_scale/plate.p_scale; rows=torch.as_tensor(interior,device=qr.device,dtype=torch.long)
    f=p[rows]/plate.p_scale
    rr=K*br-plate.eta*K*bi-M*qr[rows]-f
    ri=K*bi+plate.eta*K*br-M*qi[rows]
    return rr,ri
