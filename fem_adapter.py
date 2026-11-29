from pathlib import Path
import pandas as pd,numpy as np

def validate_frf_csv(path):
 d=pd.read_csv(path);req={'frequency_hz','center_real','center_imag','center_amp','global_rms'};missing=req-set(d.columns)
 if missing:raise ValueError(f'FEM FRF missing columns: {sorted(missing)}')
 return d
def copy_into_results(csv_path,target_dir):
 target=Path(target_dir);target.mkdir(parents=True,exist_ok=True);d=validate_frf_csv(csv_path);d.to_csv(target/'frf.csv',index=False);return target
