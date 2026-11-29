from pathlib import Path
import numpy as np,pandas as pd
from .metrics import rel_l2,rrmse

def compare(pred,ref):
 pred=Path(pred);ref=Path(ref);P={p.name:p for p in (pred/'fields').glob('f_*.npz')};R={p.name:p for p in (ref/'fields').glob('f_*.npz')};rows=[]
 for name in sorted(set(P)&set(R)):
  a=np.load(P[name]);b=np.load(R[name]);za=a['w_real']+1j*a['w_imag'];zb=b['w_real']+1j*b['w_imag'];rows.append({'frequency_hz':float(a['frequency_hz']),'relative_l2':rel_l2(za,zb),'rrmse_max':rrmse(za,zb)})
 d=pd.DataFrame(rows);d.to_csv(pred/'metrics_vs_reference.csv',index=False);return d
