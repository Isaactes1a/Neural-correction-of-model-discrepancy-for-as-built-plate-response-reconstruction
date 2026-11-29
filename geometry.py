from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class NodeCloud:
    xy: np.ndarray
    interior: np.ndarray
    boundary: dict[str,np.ndarray]
    normals: dict[str,np.ndarray]
    tangents: dict[str,np.ndarray]
    bc: dict[str,str]
    characteristic_length: float
    metadata: dict
    @property
    def n(self): return self.xy.shape[0]
    def nearest(self,point):
        p=np.asarray(point,float); return int(np.argmin(np.sum((self.xy-p)**2,axis=1)))


def _tangent(n): return np.c_[-n[:,1],n[:,0]]


def square(spec:dict)->NodeCloud:
    Lx=float(spec['Lx']); Ly=float(spec['Ly']); n=int(spec['n_side'])
    x=np.linspace(0,Lx,n); y=np.linspace(0,Ly,n); X,Y=np.meshgrid(x,y,indexing='xy'); xy=np.c_[X.ravel(),Y.ravel()]
    tol=1e-12*max(Lx,Ly,1.0)
    b={
        'x0':np.where(np.isclose(xy[:,0],0,atol=tol))[0],
        'x1':np.where(np.isclose(xy[:,0],Lx,atol=tol))[0],
        'y0':np.where(np.isclose(xy[:,1],0,atol=tol))[0],
        'y1':np.where(np.isclose(xy[:,1],Ly,atol=tol))[0],
    }
    allb=np.unique(np.concatenate(list(b.values()))); mask=np.ones(len(xy),bool); mask[allb]=False; interior=np.where(mask)[0]
    normals={
        'x0':np.tile([-1.,0.],(len(b['x0']),1)), 'x1':np.tile([1.,0.],(len(b['x1']),1)),
        'y0':np.tile([0.,-1.],(len(b['y0']),1)), 'y1':np.tile([0.,1.],(len(b['y1']),1)),
    }
    tangents={k:_tangent(v) for k,v in normals.items()}
    return NodeCloud(xy,interior,b,normals,tangents,spec['bc'],max(Lx,Ly),{'type':'square','Lx':Lx,'Ly':Ly,'n_side':n})


def circle(spec:dict)->NodeCloud:
    R=float(spec['R']); ncart=int(spec['n_cart']); nb=int(spec['n_boundary'])
    g=np.linspace(-R,R,ncart); X,Y=np.meshgrid(g,g,indexing='xy'); pts=np.c_[X.ravel(),Y.ravel()]
    h=2*R/max(ncart-1,1); rr=np.linalg.norm(pts,axis=1); inside=pts[rr<=R-0.55*h]
    th=np.linspace(0,2*np.pi,nb,endpoint=False); ring=np.c_[R*np.cos(th),R*np.sin(th)]
    xy=np.vstack([inside,ring]); interior=np.arange(len(inside)); outer=np.arange(len(inside),len(xy))
    n=ring/R; t=_tangent(n)
    return NodeCloud(xy,interior,{'outer':outer},{'outer':n},{'outer':t},spec['bc'],2*R,{'type':'circle','R':R,'n_cart':ncart,'n_boundary':nb})


def build(cfg:dict,model:str)->NodeCloud:
    spec=cfg['geometry'][model]
    return square(spec) if spec['type']=='square' else circle(spec)


def boundary_topology(cloud:NodeCloud):
    rows=[]; keys=list(cloud.boundary)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            shared=np.intersect1d(cloud.boundary[a],cloud.boundary[b])
            if len(shared): rows.append({'edge_a':a,'bc_a':cloud.bc[a],'edge_b':b,'bc_b':cloud.bc[b],'shared_nodes':shared.tolist()})
    return rows
