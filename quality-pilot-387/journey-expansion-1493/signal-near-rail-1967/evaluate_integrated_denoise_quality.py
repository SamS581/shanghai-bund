"""Fixed, source-free actual quality checks. Not a source accuracy or FPS test."""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--freeze',required=True);p.add_argument('--raw');p.add_argument('--roundtrip');p.add_argument('--filtered');p.add_argument('--out');a=p.parse_args()
def read(p):return np.array(Image.open(p).convert('RGB'),dtype=np.float64)/255
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lum(x):return x@np.array([.2126,.7152,.0722])
base=read(a.prior);assert base.shape==(512,768,3)
regions={'sky':[90,180,12,110],'water':[145,205,207,222],'rail':[145,250,255,307],'pier':[8,130,235,322],'tower':[6,53,120,198],'cloth':[300,390,210,390]}
def crop(i,r):x0,x1,y0,y1=r;return i[y0:y1,x0:x1]
def grad(i,axis):return np.diff(lum(i),axis=axis)
if not a.raw:
 result=dict(priorSHA256=hashfile(a.prior),regions=regions,edgeMasks={},criteria=dict(waterNoiseReduction=.15,skyNoiseReduction=.15,skyRawRMSMinimum=.002,railEdgeRetention=.85,towerEdgeRetention=.85,pierEdgeRetention=.75,clothEdgeRetention=.75,maxMeanRGBShift=.02,rawRoundtripMeanLevels=.5,rawRoundtripMaxLevels=3))
 for name,axis in [('rail',0),('pier',1),('tower',1),('cloth',1)]:
  g=np.abs(grad(crop(base,regions[name]),axis));q=max(.06,float(np.quantile(g,.75)));mask=np.flatnonzero(g.ravel()>=q);assert len(mask)>0
  result['edgeMasks'][name]=dict(axis=axis,threshold=q,flatIndices=mask.tolist())
 Path(a.freeze).write_text(json.dumps(result,indent=2))
else:
 F=json.load(open(a.freeze));assert F['priorSHA256']==hashfile(a.prior);raw=read(a.raw);rt=read(a.roundtrip);filtered=read(a.filtered);assert raw.shape==rt.shape==filtered.shape==base.shape
 d=np.abs(raw-rt)*255;C=F['criteria'];res=dict(rawExactPrior=bool(np.array_equal(raw,base)),rawRoundtripMeanLevels=float(d.mean()),rawRoundtripMaxLevels=float(d.max()),distinctFiltered=bool(np.any(filtered!=raw)),regions={})
 for n,r in F['regions'].items():
  b=crop(raw,r);f=crop(filtered,r);v=dict(meanRGBShift=float(np.abs(b.mean((0,1))-f.mean((0,1))).max()))
  if n in ('water','sky'):
   def rms(z):z=lum(z);return float(np.sqrt(np.mean((z-gaussian_filter(z,1.0))**2)))
   u,t=rms(b),rms(f);v.update(rawHighpassRMS=u,filteredHighpassRMS=t,noiseReduction=(u-t)/max(u,1e-12));v['pass']=v['meanRGBShift']<=C['maxMeanRGBShift'] and (n=='sky' and u<C['skyRawRMSMinimum'] or v['noiseReduction']>=C[n+'NoiseReduction'])
  else:
   m=F['edgeMasks'][n];inds=np.array(m['flatIndices']);g=np.abs(grad(b,m['axis'])).ravel()[inds];h=np.abs(grad(f,m['axis'])).ravel()[inds];v.update(edgeRetention=float(h.mean()/g.mean()),edgeCount=len(inds));v['pass']=v['meanRGBShift']<=C['maxMeanRGBShift'] and v['edgeRetention']>=C[n+'EdgeRetention']
  res['regions'][n]=v
 res['passQuantitative']=bool(res['rawExactPrior'] and res['rawRoundtripMeanLevels']<=C['rawRoundtripMeanLevels'] and res['rawRoundtripMaxLevels']<=C['rawRoundtripMaxLevels'] and res['distinctFiltered'] and all(x['pass'] for x in res['regions'].values()));Path(a.out).write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
