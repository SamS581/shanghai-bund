"""Visual comparison of actual physical radiance after existing guide-based
noise filter; Standard display transfer only. Optional subtle lens bloom from
actual high-intensity samples, not source image or painted glow."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');out={};sheet=Image.new('RGB',(960,760),'#222');draw=ImageDraw.Draw(sheet)
def display(a):
 c=np.clip(a,0,1);return np.uint8(np.round(np.where(c<=.0031308,12.92*c,1.055*np.power(c,1/2.4)-.055)*255))
for j,k in enumerate(('prior','candidate')):
 raw=np.load(R/f'northern-night-guide-railbalance52-{k}-private.npz')['radiance'];den=np.load(R/f'night-guide-denoised-railbalance52-{k}-radiance-private.npz')['radiance'];L=den@np.array([.2126,.7152,.0722]);bright=den*np.maximum(L-1.6,0)[...,None]/np.maximum(L[...,None],1e-6);bloom=.016*gaussian_filter(bright,(5.,5.,0))+.006*gaussian_filter(bright,(16.,16.,0));glow=den+bloom
 for a,n in ((raw,'raw'),(den,'denoised'),(glow,'denoised-glare')):
  im=Image.fromarray(display(a));im.save(R/f'night-railbalance52-{k}-{n}-actual-private.png');col={'raw':0,'denoised':1,'denoised-glare':2}[n];sheet.paste(im.resize((320,240)),(col*320,j*260+20));draw.text((col*320+4,j*260+4),k+' '+n,fill='white')
 # fixed broad lower/pavement luminance diagnostic (not source photometry).
 h,w=L.shape;yy,xx=np.mgrid[:h,:w];m=(yy>.66*h)&(yy<.94*h)&(xx<.65*w);v0=L[m];out[k]=dict(regionMedianLinear=float(np.median(v0)),regionP10=float(np.quantile(v0,.1)),regionP90=float(np.quantile(v0,.9)),pixels=int(m.sum()))
sheet=sheet.crop((0,0,960,520));sheet.save(R/'night-railbalance52-actual-comparison-private.jpg',quality=94);(R/'night-railbalance52-physical-appearance-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
