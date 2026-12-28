"""Fixed geometric screen regions for actual physical light-balance diagnostic;
not a claim of source exposure matching or surveyed photometry."""
import numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');out={}
for k in ('prior','candidate'):
 a=np.load(R/f'night-guide-denoised-railbalance52-{k}-radiance-private.npz')['radiance'];h,w=a.shape[:2];L=a@np.array([.2126,.7152,.0722]);y,x=np.mgrid[:h,:w];m=(y>.59*h)&(y<.93*h)&(x>.65*w)&(x<.90*w);v=L[m];out[k]=dict(regionMedian=float(np.median(v)),regionP90=float(np.quantile(v,.9)),regionP99=float(np.quantile(v,.99)),nearWhiteLinearFraction=float((v>.8).mean()),count=int(m.sum()))
(R/'night-railbalance52-highlight-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
