from __future__ import annotations
import math
import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self,cloud,plate,cfg):
        super().__init__(); self.L=plate.L; self.cf=plate.c_f; self.enabled=bool(cfg['network']['fourier']['enabled']); self.beta=float(cfg['network']['fourier']['beta']); self.nf=int(cfg['network']['fourier']['n_frequencies']); self.center=torch.tensor(.5*(cloud.xy.min(0)+cloud.xy.max(0)),dtype=torch.float64)
    @property
    def dim(self): return 2+(4*self.nf if self.enabled else 0)
    def forward(self,xy,f):
        c=self.center.to(xy.device,xy.dtype); z=(xy-c)/self.L; feats=[z]
        if not self.enabled:return z
        if not torch.is_tensor(f): f=torch.tensor(float(f),device=xy.device,dtype=xy.dtype)
        f=f.to(xy.device,xy.dtype); omega=2*math.pi*torch.clamp(f,min=0); k=torch.sqrt(omega/max(self.cf,1e-30))*self.L*self.beta
        if k.ndim==0:k=k.view(1,1)
        elif k.ndim==1:k=k.view(-1,1)
        for j in range(1,self.nf+1):
            ax=j*k*z[:,0:1]; ay=j*k*z[:,1:2]; feats += [torch.sin(ax),torch.cos(ax),torch.sin(ay),torch.cos(ay)]
        return torch.cat(feats,1)

class SpatialMLP(nn.Module):
    def __init__(self,cloud,plate,cfg):
        super().__init__();self.enc=Encoder(cloud,plate,cfg);act={'tanh':nn.Tanh,'silu':nn.SiLU,'gelu':nn.GELU}[cfg['network'].get('activation','tanh')];layers=[];d=self.enc.dim
        n_out = int(cfg['network'].get('n_output_channels', 2))
        for w in cfg['network']['hidden_layers']:layers += [nn.Linear(d,int(w)),act()];d=int(w)
        layers.append(nn.Linear(d,n_out));self.net=nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.xavier_normal_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,xy,f):return self.net(self.enc(xy,f))

class BroadbandMLP(nn.Module):
    def __init__(self,cloud,plate,cfg):
        super().__init__();self.enc=Encoder(cloud,plate,cfg);self.fmin=float(cfg['frequency']['min_hz']);self.fmax=float(cfg['frequency']['max_hz']);act={'tanh':nn.Tanh,'silu':nn.SiLU,'gelu':nn.GELU}[cfg['network'].get('activation','tanh')];layers=[];d=self.enc.dim+1
        n_out = int(cfg['network'].get('n_output_channels', 2))
        for w in cfg['network']['hidden_layers']:layers += [nn.Linear(d,int(w)),act()];d=int(w)
        layers.append(nn.Linear(d,n_out));self.net=nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.xavier_normal_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,xy,f):
        if not torch.is_tensor(f): ft=torch.full((len(xy),),float(f),device=xy.device,dtype=xy.dtype)
        else:
            ft=f.to(xy.device,xy.dtype);ft=ft.expand(len(xy)) if ft.numel()==1 else ft.reshape(-1)
        e=self.enc(xy,ft); fn=((ft-(self.fmin+self.fmax)/2)/max((self.fmax-self.fmin)/2,1e-12)).view(-1,1);return self.net(torch.cat([e,fn],1))

def modal_scale(f,f_fixed,f_mode,eta):
    w=2*math.pi*f;wf=2*math.pi*f_fixed;wb=2*math.pi*f_mode;return ((1+1j*eta)*wb**2-wf**2)/((1+1j*eta)*wb**2-w**2)
