from __future__ import annotations
import copy
from pathlib import Path
import numpy as np,pandas as pd
from .geometry import square, build as build_cloud
from .rbffd import build
from .boundary import edge_operator_coeffs, _rows_for_edge
from .metrics import rel_l2
from .config import output_root
from .utils import ensure

def run(cfg):
 v=cfg['verification'];R=[];L=1.0
 ops=['dx','dy','dxx','dxy','dyy','dxxx','dxxy','dxyy','dyyy','biharmonic']
 nu=float(cfg['material']['nu'])
 for n in v['node_levels']:
  cloud=square({'Lx':L,'Ly':L,'n_side':int(n),'bc':{'x0':'simply_supported','x1':'simply_supported','y0':'simply_supported','y1':'simply_supported'}});x,y=cloud.xy[:,0],cloud.xy[:,1];a=np.pi;b=2*np.pi;u=np.sin(a*x)*np.sin(b*y);truth={'dx':a*np.cos(a*x)*np.sin(b*y),'dxx':-a*a*u,'dxxx':-a**3*np.cos(a*x)*np.sin(b*y),'biharmonic':(a*a+b*b)**2*u}
  # boundary-test cloud: mixed BCs so that dn (clamped), Mnn (SS/free) and Vn (free) all appear
  bcloud=square({'Lx':L,'Ly':L,'n_side':int(n),'bc':{'x0':'clamped','x1':'simply_supported','y0':'free','y1':'free'}})
  bx,by=bcloud.xy[:,0],bcloud.xy[:,1];bu=np.sin(a*bx)*np.sin(b*by)
  # non-vanishing manufactured field for the boundary operators (avoids zero
  # relative-error artifacts on edges where sin(pi x) sin(2 pi y) vanishes)
  bv=np.cos(2*bx)*np.cos(3*by)
  dtruth={'dx':a*np.cos(a*bx)*np.sin(b*by),'dy':b*np.sin(a*bx)*np.cos(b*by),
          'dxx':-a*a*bu,'dxy':a*b*np.cos(a*bx)*np.cos(b*by),'dyy':-b*b*bu,
          'dxxx':-a**3*np.cos(a*bx)*np.sin(b*by),'dxxy':-a*a*b*np.sin(a*bx)*np.cos(b*by),
          'dxyy':-a*b*b*np.cos(a*bx)*np.sin(b*by),'dyyy':-b**3*np.sin(a*bx)*np.cos(b*by)}
  vtruth={'dx':-2*np.sin(2*bx)*np.cos(3*by),'dy':-3*np.cos(2*bx)*np.sin(3*by),
          'dxx':-4*bv,'dxy':6*np.sin(2*bx)*np.sin(3*by),'dyy':-9*bv,
          'dxxx':8*np.sin(2*bx)*np.cos(3*by),'dxxy':12*np.cos(2*bx)*np.sin(3*by),
          'dxyy':18*np.sin(2*bx)*np.cos(3*by),'dyyy':27*np.cos(2*bx)*np.sin(3*by)}
  for p in v['poly_degrees']:
   npb=(p+1)*(p+2)//2
   for ns in v['stencil_sizes']:
    if ns<=npb or ns>cloud.n:continue
    reg=float(cfg['rbffd'].get('regularization',1e-12))
    B=build(cloud.xy,int(p),int(ns),reg,None,ops=ops,verbose=False,stats=True)
    Bb=build(bcloud.xy,int(p),int(ns),reg,None,ops=ops,verbose=False,stats=True)
    row={'n_side':n,'nodes':cloud.n,'poly_degree':p,'stencil_size':ns}
    for k,t in truth.items():row['error_'+k]=rel_l2(B.apply(k,u,cloud.interior),t[cloud.interior])
    # boundary operator tests on the mixed-BC cloud
    for kind in ('dn','Mnn','Vn'):
     approx=[];exact=[]
     order={'dn':1,'Mnn':2,'Vn':3}[kind]
     for edge in bcloud.boundary:
      rows,nv,tv=_rows_for_edge(bcloud,edge)
      if len(rows)==0:continue
      bc=bcloud.bc[edge]
      if kind=='dn' and bc!='clamped':continue
      if kind=='Mnn' and bc=='clamped':continue
      if kind=='Vn' and bc!='free':continue
      coeff=edge_operator_coeffs(kind,rows,nv,tv,L,nu)
      valv=np.zeros(len(rows))
      for k,c in coeff.items():valv=valv+c*Bb.apply(k,bv,rows)
      approx.append(valv)
      valtv=np.zeros(len(rows))
      for k,c in coeff.items():valtv=valtv+c*vtruth[k][rows]
      exact.append(valtv)
     if approx:
      A=np.concatenate(approx);E=np.concatenate(exact)
      row['error_'+kind]=rel_l2(A,E)
      # scale-normalized absolute error avoids zero-operator-value artifacts
      row['abs_error_'+kind]=float(np.linalg.norm(A-E)/(np.linalg.norm(bv)*L**order))
     else:row['error_'+kind]=np.nan
    row['max_stencil_condition']=float(B.meta.get('max_stencil_condition',np.nan))
    row['max_weight_norm']=float(max(B.meta.get('max_weight_norm',{}).values() or [np.nan]))
    R.append(row);print(row)
 out=ensure(output_root(cfg)/'operator_verification');d=pd.DataFrame(R);d.to_csv(out/'operator_convergence.csv',index=False);return d
