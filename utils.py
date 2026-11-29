from __future__ import annotations
from pathlib import Path
import json, random, time
import numpy as np
import torch


def ensure(path):
    p=Path(path); p.mkdir(parents=True,exist_ok=True); return p


def seed_all(seed:int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def device_from(cfg):
    d=cfg['project'].get('device','auto')
    return torch.device('cuda' if d=='auto' and torch.cuda.is_available() else ('cpu' if d=='auto' else d))


def dtype_from(cfg):
    return torch.float64 if cfg['project'].get('dtype','float64')=='float64' else torch.float32


def json_save(obj,path):
    def conv(x):
        if isinstance(x,(np.integer,np.floating)): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,Path): return str(x)
        return str(x)
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=conv),encoding='utf-8')


def env_summary():
    return {
        'torch':torch.__version__, 'numpy':np.__version__, 'cuda_available':torch.cuda.is_available(),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def configure_runtime(cfg):
    """Limit CPU/GPU resource pressure for interactive workstations.

    PyTorch defaults to one thread per physical core, which oversubscribes a
    shared workstation when several python processes (or other user jobs) run
    at the same time and can make the machine unresponsive.  The runtime
    section of the YAML config controls the thread count; training jobs remain
    sequential and release GPU cache between frequency runs.
    """
    n_threads = max(1, int(cfg.get("runtime", {}).get("num_threads", 2)))
    torch.set_num_threads(n_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # interop threads can only be set once per process; ignore re-entry.
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

class Timer:
    def __enter__(self): self.t=time.perf_counter(); return self
    def __exit__(self,*args): self.elapsed=time.perf_counter()-self.t


def dataframe_markdown(frame, floatfmt=".5g"):
    """Render a small DataFrame as Markdown without optional tabulate."""
    import pandas as pd

    d = frame.copy()
    def render(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return format(float(value), floatfmt)
        return str(value).replace("|", "\\|")
    header = "| " + " | ".join(map(str, d.columns)) + " |"
    rule = "| " + " | ".join(["---"] * len(d.columns)) + " |"
    body = ["| " + " | ".join(render(v) for v in row) + " |" for row in d.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *body])
