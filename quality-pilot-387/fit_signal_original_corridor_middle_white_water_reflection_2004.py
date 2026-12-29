"""Fit the missing warm-white distant reflection from static training-only water patches.
Use observed color column bearings and angular depression intensity falloff; the
apparent emitter is not a surveyed light or physically recovered wave state.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d,gaussian_filter
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.loads((R/'original-corridor-middle-foreground-train-cameras-private.json').read_text());B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);obs=[];pixels=[];profiles=[];texture=[];clipped=[];sheet=Image.new('RGB',(800,200*((len(C)+1)//2)),'#222');draw=ImageDraw.Draw(sheet)
for k,q in enumerate(C):
 row=q['row'];assert q['part']=='train';im=np.asarray(Image.open(R/f'original-corridor-middle-foreground-{row}-train-source-private.jpg').convert('RGB'),np.float32)/255;W,H=q['resolution'];y,x=np.meshgrid(np.arange(H),np.arange(W),indexing='ij');water=(y>340)&(y<570);rgb=im;lum=rgb.mean(-1);base=np.median(lum[:,int(.39*W):int(.56*W)],axis=1)[:,None];white=water&(x>.69*W)&(lum>base+.065)&(rgb[:,:,0]-rgb[:,:,1]<.12)&(rgb[:,:,1]-rgb[:,:,0]<.10)&(rgb[:,:,0]-rgb[:,:,2]<.20)&(lum>.52);hist=gaussian_filter1d(white.sum(0).astype(float),5);p=int(np.argmax(hist));white&=(abs(x-p)<.09*W)
 if white.sum()<600:continue
 cx=float(np.median(x[white]));cy=float(np.median(y[white]));ray=B@np.asarray(q['cameraFrame']).T@np.r_[(np.array([cx,cy])-q['principal'])/q['focalPx'],1.];ray=ray[:2]/np.linalg.norm(ray[:2]);origin=(B@np.asarray(q['cameraLocalM']))[:2];spread=float(np.quantile(abs(x[white]-cx),.75)/q['focalPx']);
 if cx+2*spread*q['focalPx']>W-15 or float((x[white]>W-12).mean())>.03:
  clipped.append(row);continue
 obs.append(dict(row=row,origin=origin.tolist(),ray=ray.tolist(),centerPx=[cx,cy],quantileAngularSpreadRad=spread,count=int(white.sum())));pixels.append(im[white]);
 # Broad source streaks vary with downward angle rather than remaining opaque
 # all the way to the walking edge. Sample the column relative to local water.
 rr=np.stack([(x-q['principal'][0])/q['focalPx'],(y-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@np.asarray(q['cameraFrame']);depress=np.arctan2(-rr[:,:,1],np.linalg.norm(rr[:,:,[0,2]],axis=-1));bins=np.linspace(.025,.39,8);pp=[]
 for lo,hi in zip(bins[:-1],bins[1:]):
  m=(depress>=lo)&(depress<hi)&(abs(x-cx)<max(18,spread*q['focalPx']*1.5))&(y>280)&(y<680)&(abs(rgb[:,:,0]-rgb[:,:,1])<.16)&(lum>.36)
  pp.append(float(np.percentile(np.clip(lum[m]-np.broadcast_to(base,lum.shape)[m],0,1),80))if m.sum()>80 else None)
 profiles.append(pp)
 # Source-only spatial texture diagnostic in neutral actual water, excluding
 # major reflection bands and high-saturation pixels; not wave geometry.
 patch=lum[370:520,int(.30*W):int(.44*W)];hp=patch-gaussian_filter(patch,2.5);dx=np.diff(hp,axis=1);dy=np.diff(hp,axis=0);texture.append(dict(row=row,highpassStd=float(np.std(hp)),dxStd=float(np.std(dx)),dyStd=float(np.std(dy))))
 img=Image.fromarray(np.uint8(im*255));d=ImageDraw.Draw(img);d.rectangle((int(cx-spread*q['focalPx']),340,int(cx+spread*q['focalPx']),570),outline='#24ff8f',width=3);X=(k%2)*400;Y=(k//2)*200;sheet.paste(img.resize((400,190)),(X,Y+10));draw.text((X+3,Y+1),f'{row} white band training',fill='white')
assert len(obs)>=5

def fit(obs):
 a=np.array([v['origin']for v in obs]);d=np.array([v['ray']for v in obs]);n=np.stack([-d[:,1],d[:,0]],-1);p=np.linalg.lstsq(n,np.sum(n*a,axis=1),rcond=None)[0]
 def fun(p):
  w=p-a;w/=np.linalg.norm(w,axis=1,keepdims=True).clip(1e-6);return np.arctan2(np.sum(n*w,axis=1),np.sum(d*w,axis=1))
 p=least_squares(fun,p,loss='soft_l1',f_scale=.015).x;return p,fun(p)
p,e=fit(obs);loo=[]
for k,o in enumerate(obs):
 a,_=fit(obs[:k]+obs[k+1:]);d=np.asarray(o['ray']);w=a-o['origin'];w/=np.linalg.norm(w);loo.append(abs(np.arctan2(d[0]*w[1]-d[1]*w[0],d@w)))
D=np.linalg.norm(np.array([o['origin']for o in obs])-p,axis=1);profileMatrix=np.array([[np.nan if v is None else v for v in pp]for pp in profiles]);profile=np.nanmedian(profileMatrix,axis=0);rec=dict(kind='warm_white',excludedClippedTrainingViews=clipped,apparentEmitterXY=p.tolist(),trainingViews=len(obs),samples=int(sum(o['count']for o in obs)),medianAngularErrorDeg=float(np.degrees(np.median(abs(e)))),leaveOneMedianDeg=float(np.degrees(np.median(loo))),leaveOneMaxDeg=float(np.degrees(max(loo))),medianDistanceM=float(np.median(D)),bandSpreadRad=float(np.median([o['quantileAngularSpreadRad']for o in obs])),medianSourceRGB=np.median(np.concatenate(pixels),axis=0).tolist(),angularDepressionBinEdges=bins.tolist(),intensityProfile=[None if np.isnan(v)else float(v)for v in profile],neutralTextureDiagnostics=texture,accepted=bool(150<np.median(D)<2500 and np.degrees(np.median(loo))<2 and np.degrees(max(loo))<7),limits='Source training appearance-only fit. Apparent bright band bearing and depression profile, no exact emitter geometry, reflection radiometry, hydrodynamics or full physical lighting claim. No heldout source used.')
(R/'original-corridor-middle-white-water-reflection-fit-private.json').write_text(json.dumps(rec,indent=2));sheet.save(R/'original-corridor-middle-white-water-reflection-fit-review-private.jpg',quality=92);print({k:v for k,v in rec.items()if k not in ('apparentEmitterXY','neutralTextureDiagnostics','angularDepressionBinEdges')},flush=True)
