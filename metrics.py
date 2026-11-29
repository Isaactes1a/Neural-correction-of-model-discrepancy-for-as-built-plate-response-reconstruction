import numpy as np
def rel_l2(a,b):return float(np.linalg.norm(np.ravel(a-b))/max(np.linalg.norm(np.ravel(b)),1e-30))
def rrmse(a,b):return float(np.sqrt(np.mean(np.abs(a-b)**2))/max(np.max(np.abs(b)),1e-30))
