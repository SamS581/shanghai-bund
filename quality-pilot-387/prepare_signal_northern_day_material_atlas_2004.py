"""Prepare a private daytime texture approximation on the selected fixed
northern skyline UVs. Matched training reference material patches from
actual day photographs, rectified locally; no held-out texture used.
Unobserved facades retain explicitly approximate neutralized dusk detail."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'northern-day-facade-transfer-marks-private.json'));root=Path('restore/daynight-review')
src0=Image.open(R/'northern-missing-skyline-training78-private.jpg').convert('RGB');src=np.asarray(src0).astype(float)/255
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def enc(x):x=np.clip(x,0,1);return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def warp(im,quad,w,h):
 P=np.array([[0,0],[1,0],[1,1],[0,1]],float);Q=np.asarray(quad,float);A=[];b=[]
 for (x,y),(u,v) in zip(P,Q):
  A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 a=np.linalg.solve(A,b);H=np.r_[a,1].reshape(3,3);xx,yy=np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h));xy=np.stack([xx,yy,np.ones_like(xx)],-1)@H.T;u=xy[...,0]/xy[...,2];v=xy[...,1]/xy[...,2]
 return np.stack([map_coordinates(im[...,k],[v,u],order=1,mode='nearest',prefilter=False) for k in range(3)],-1)
ims={d['photo']:np.asarray(Image.open(root/f"{d['photo']}-1800-private.jpg").convert('RGB')).astype(float)/255 for d in D['training']}
rat=[];patches=[]
for d in D['training']:
 x0,y0,x1,y1=d['target'];w=(x1-x0)*3;h=(y1-y0)*3;im=warp(ims[d['photo']],d['quad'],w,h);prior=src[y0:y1,x0:x1,:];r=np.median(lin(im).reshape(-1,3),0)/np.maximum(np.median(lin(prior).reshape(-1,3),0),.035);rat.append(r);patches.append(im)
# Robust source-based diffuse chromatic calibration only; no daylight emission.
ratio=np.clip(np.median(rat,axis=0),.62,1.50)**.65
atlas=enc(lin(np.asarray(src0.resize((4500,1800),Image.Resampling.BICUBIC)).astype(float)/255)*ratio)
rows=[];reserve=np.asarray(Image.open(root/f"{D['reserve']}-1800-private.jpg").convert('RGB')).astype(float)/255
sheet=Image.new('RGB',(960,540),'#222');draw=ImageDraw.Draw(sheet)
for j,(d,p,r) in enumerate(zip(D['training'],patches,D['reservePatches'])):
 x0,y0,x1,y1=np.array(d['target'])*3;h,w=p.shape[:2];yy,xx=np.mgrid[:h,:w];edge=np.clip(np.minimum.reduce([xx,yy,w-1-xx,h-1-yy])/9,0,1)[...,None];prior=atlas[y0:y1,x0:x1].copy();candidate=p*edge+prior*(1-edge)
 a,b,c,e=r['box'];hld=reserve[b:e,a:c];v0=np.median(prior.reshape(-1,3),0);v1=np.median(p.reshape(-1,3),0);v2=np.median(hld.reshape(-1,3),0)
 accepted=bool(np.mean(abs(v1-v2))<np.mean(abs(v0-v2)))
 if accepted:atlas[y0:y1,x0:x1]=candidate
 rows.append(dict(name=d['name'],priorMedianColorError=float(np.mean(abs(v0-v2))),dayTrainingMedianColorError=float(np.mean(abs(v1-v2))),transferredPixels=int(w*h),selected=accepted))
 for k,(lab,a0) in enumerate([('calibrated dusk base',prior),('local observed day facade',p),('reserved real day material',hld)]):
  a1=Image.fromarray(np.uint8(np.clip(a0*255,0,255)));sheet.paste(a1.resize((320,150)),(320*k,j*180+20));draw.text((320*k+4,j*180+4),d['name']+' '+lab,fill='white')
Image.fromarray(np.uint8(np.clip(atlas*255,0,255))).save(R/'northern-day-contiguous-material-atlas-private.jpg',quality=96,subsampling=0)
sheet.save(R/'northern-day-contiguous-material-source-comparison-private.jpg',quality=93)
out=dict(dayTrainingImages=len(ims),wholePhotoReserve=1,rectifiedRegions=len(rows),sourcePixels=sum(r['transferredPixels'] for r in rows if r['selected']),baseLinearColorGain=ratio.tolist(),regions=rows,limits=D['limits'])
(R/'northern-day-contiguous-material-audit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
