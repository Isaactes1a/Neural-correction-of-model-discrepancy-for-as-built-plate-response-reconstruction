from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from math import factorial
import hashlib, json
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

OPS={
 'dx':[(1.,1,0)],'dy':[(1.,0,1)],'dxx':[(1.,2,0)],'dxy':[(1.,1,1)],'dyy':[(1.,0,2)],
 'dxxx':[(1.,3,0)],'dxxy':[(1.,2,1)],'dxyy':[(1.,1,2)],'dyyy':[(1.,0,3)],
 'biharmonic':[(1.,4,0),(2.,2,2),(1.,0,4)]
}

CACHE_VERSION = 2

# Analytic derivatives of phi=r^7. Values at r=0 vanish for derivative order <7.
def _d7(x,y,a,b):
    r=np.sqrt(x*x+y*y)
    if (a,b)==(1,0): return 7*x*r**5
    if (a,b)==(0,1): return 7*y*r**5
    if (a,b)==(2,0): return 7*r**3*(6*x*x+y*y)
    if (a,b)==(1,1): return 35*x*y*r**3
    if (a,b)==(0,2): return 7*r**3*(x*x+6*y*y)
    if (a,b)==(3,0): return 105*x*r*(2*x*x+y*y)
    if (a,b)==(2,1): return 35*y*r*(4*x*x+y*y)
    if (a,b)==(1,2): return 35*x*r*(x*x+4*y*y)
    if (a,b)==(0,3): return 105*y*r*(x*x+2*y*y)
    q=np.where(r>0,r,1.)
    if (a,b)==(4,0): out=105*(8*x**4+8*x*x*y*y+y**4)/q
    elif (a,b)==(2,2): out=35*(4*x**4+11*x*x*y*y+4*y**4)/q
    elif (a,b)==(0,4): out=105*(x**4+8*x*x*y*y+8*y**4)/q
    else: raise KeyError((a,b))
    return np.where(r>0,out,0.)

def powers(p): return [(a,t-a) for t in range(p+1) for a in range(t+1)]
def op_order(name): return sum(OPS[name][0][1:])
def rhs_rbf(q,name):
    # q = centers - evaluation center; L acts on evaluation coordinate, hence -q.
    x=-q[:,0]; y=-q[:,1]; out=np.zeros(len(q))
    for c,a,b in OPS[name]: out+=c*_d7(x,y,a,b)
    return out

def rhs_poly(ps,name):
    out=np.zeros(len(ps))
    for j,(A,B) in enumerate(ps):
        for c,a,b in OPS[name]:
            if A==a and B==b: out[j]+=c*factorial(A)*factorial(B)
    return out

@dataclass
class Bundle:
    xy:np.ndarray; indices:np.ndarray; weights:dict[str,np.ndarray]; meta:dict
    def apply(self,name,u,rows=None):
        r=np.arange(self.n) if rows is None else np.asarray(rows,int); return np.sum(self.weights[name][r]*u[self.indices[r]],axis=1)
    @property
    def n(self): return self.xy.shape[0]
    def matrix(self,name,rows=None):
        r=np.arange(self.n) if rows is None else np.asarray(rows,int); s=self.indices.shape[1]
        return csr_matrix((self.weights[name][r].ravel(),(np.repeat(np.arange(len(r)),s),self.indices[r].ravel())),shape=(len(r),self.n))
    def torch(self,device,dtype): return TBundle(torch.as_tensor(self.indices,device=device,dtype=torch.long),{k:torch.as_tensor(v,device=device,dtype=dtype) for k,v in self.weights.items()})

@dataclass
class TBundle:
    indices:torch.Tensor; weights:dict[str,torch.Tensor]
    def apply(self,name,u,rows=None):
        if rows is None: idx=self.indices; w=self.weights[name]
        else:
            r=torch.as_tensor(rows,device=u.device,dtype=torch.long); idx=self.indices[r]; w=self.weights[name][r]
        g=u[idx] if u.ndim==1 else u[idx,:]
        return (w*g).sum(1) if u.ndim==1 else (w[...,None]*g).sum(1)


def signature(xy, poly_degree, stencil_size, regularization, phs_power=7, ops=None):
    """Deterministic, complete parameter signature for the RBF-FD cache."""
    ops = ops or list(OPS)
    xy_hash = hashlib.sha1(np.ascontiguousarray(np.asarray(xy, float)).tobytes()).hexdigest()
    ops_sig = ",".join(sorted(ops))
    return (
        f"v{CACHE_VERSION}|phs{int(phs_power)}|p{int(poly_degree)}|ns{int(stencil_size)}"
        f"|reg{float(regularization)!r}|ops[{ops_sig}]|xy{xy_hash[:20]}"
    )


def _meta_matches(meta, poly_degree, stencil_size, regularization, phs_power, ops):
    return (
        int(meta.get("cache_version", -1)) == CACHE_VERSION
        and int(meta.get("phs_power", -1)) == int(phs_power)
        and int(meta.get("poly_degree", -1)) == int(poly_degree)
        and int(meta.get("stencil_size", -1)) == int(stencil_size)
        and abs(float(meta.get("regularization", -1.0)) - float(regularization)) < 1e-30
        and sorted(meta.get("ops", [])) == sorted(ops)
    )


def build(xy,poly_degree=6,stencil_size=61,regularization=1e-12,cache=None,ops=None,verbose=True,stats=False,phs_power=7):
    xy=np.asarray(xy,float); ops=ops or list(OPS); ps=powers(int(poly_degree)); npb=len(ps); n=len(xy); stencil_size=min(int(stencil_size),n)
    if stencil_size<=npb: raise ValueError(f'stencil_size={stencil_size} must exceed polynomial basis size={npb}')
    sig=signature(xy,poly_degree,stencil_size,regularization,phs_power,ops)
    key=hashlib.sha1(sig.encode()).hexdigest()[:24]
    cp=Path(cache)/f'op_{key}.npz' if cache else None
    if cp and cp.exists():
        z=np.load(cp,allow_pickle=False); meta=json.loads(str(z['meta'].item()))
        if _meta_matches(meta,poly_degree,stencil_size,regularization,phs_power,ops):
            return Bundle(xy,z['idx'],{k:z['w_'+k] for k in ops},meta)
        print(f'[RBF-FD] cache mismatch, rebuilding ({sig})',flush=True)
    dist,idx=cKDTree(xy).query(xy,k=stencil_size); W={k:np.zeros((n,stencil_size)) for k in ops}
    max_cond=0.0; max_weight_norm={k:0.0 for k in ops}
    for i in range(n):
        h=max(float(dist[i,-1]),1e-15); q=(xy[idx[i]]-xy[i])/h
        dq=q[:,None,:]-q[None,:,:]; Phi=np.linalg.norm(dq,axis=2)**7
        P=np.column_stack([(q[:,0]**a)*(q[:,1]**b) for a,b in ps])
        A=np.block([[Phi+float(regularization)*np.eye(stencil_size),P],[P.T,np.zeros((npb,npb))]])
        R=np.zeros((stencil_size+npb,len(ops)))
        for j,k in enumerate(ops): R[:stencil_size,j]=rhs_rbf(q,k); R[stencil_size:,j]=rhs_poly(ps,k)
        try:
            sol=np.linalg.solve(A,R)
            if not np.all(np.isfinite(sol)): raise np.linalg.LinAlgError('non-finite stencil solve')
        except np.linalg.LinAlgError:
            sol=np.linalg.lstsq(A,R,rcond=1e-12)[0]
        for j,k in enumerate(ops):
            W[k][i]=sol[:stencil_size,j]/h**op_order(k)
            if stats:
                max_weight_norm[k]=max(max_weight_norm[k],float(np.linalg.norm(W[k][i])))
        if stats: max_cond=max(max_cond,float(np.linalg.cond(A)))
        if verbose and n>100 and (i+1)%max(n//10,1)==0: print(f'[RBF-FD] {i+1}/{n}')
    meta={'cache_version':CACHE_VERSION,'phs_power':int(phs_power),'poly_degree':int(poly_degree),
          'stencil_size':stencil_size,'regularization':float(regularization),'ops':list(ops),
          'n_nodes':int(n)}
    if stats:
        meta['max_stencil_condition']=max_cond; meta['max_weight_norm']=max_weight_norm
    B=Bundle(xy,idx,W,meta)
    if cp:
        cp.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(cp,idx=idx,meta=np.array(json.dumps(meta)),**{'w_'+k:v for k,v in W.items()})
    return B
