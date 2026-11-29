import numpy as np,pandas as pd
from scipy.signal import find_peaks
def detect(f,a,prominence=.03):
 f=np.asarray(f);a=np.asarray(a);p=max((a.max()-a.min())*prominence,1e-30);ids,props=find_peaks(a,prominence=p);return pd.DataFrame({'frequency_hz':f[ids],'amplitude':a[ids],'prominence':props.get('prominences',np.nan)})
