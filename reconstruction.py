from pathlib import Path
import numpy as np,pandas as pd
from scipy.interpolate import interp1d

def _interp(f,z,q):return interp1d(f,z.real,bounds_error=False,fill_value=0)(q)+1j*interp1d(f,z.imag,bounds_error=False,fill_value=0)(q)
def run(frf_csv,pressure,out,duration=2.,dt=.001):
 frf=pd.read_csv(frf_csv);f=frf.frequency_hz.to_numpy();z=frf.center_real.to_numpy()+1j*frf.center_imag.to_numpy();H=z/pressure;t=np.arange(0,duration,dt);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 tones=[(20,1),(100,1),(150,.7),(200,.7)];p=np.zeros_like(t);u=np.zeros_like(t)
 for ft,a in tones:p+=pressure*a*np.cos(2*np.pi*ft*t);u+=np.real(pressure*a*_interp(f,H,ft)*np.exp(1j*2*np.pi*ft*t))
 pd.DataFrame({'time_s':t,'load':p,'response':u}).to_csv(out/'multitone_response.csv',index=False)
 rng=np.random.default_rng(1234);pr=pressure*rng.normal(size=len(t));F=np.fft.rfft(pr);ff=np.fft.rfftfreq(len(t),dt);U=F*_interp(f,H,ff);ur=np.fft.irfft(U,n=len(t));pd.DataFrame({'time_s':t,'load':pr,'response':ur}).to_csv(out/'random_response.csv',index=False);pd.DataFrame({'frequency_hz':ff,'load_spectrum_amp':np.abs(F),'response_spectrum_amp':np.abs(U)}).to_csv(out/'random_spectrum.csv',index=False);return out
