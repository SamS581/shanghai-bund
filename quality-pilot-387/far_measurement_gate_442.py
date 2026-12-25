"""Project independent cross-supported 3D reference maps into source crops.
Only trust pixels corroborated by multiple different reference maps. Gate
photographic projection on a fixed authored mesh without view-time changes."""
import json,numpy as np,warnings
from scipy.ndimage import minimum_filter
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');base=p/'physical-sources-442-east';out=p/'far-measurement-gate-442';out.mkdir(exist_ok=True)
m=json.load(open(base/'manifest.json'));grouped={}
for dirname in ['dense-city-410','dense-oblique-north-438','dense-oblique-south-438']:
 for f in sorted((p/dirname).glob('*-east.npz')):
  q=np.load(f);x=q['world'][q['valid']&(q['agree']>=2)];grouped.setdefault(f.stem.split('-')[0],[]).append(x)
points=[(i,np.concatenate(x)) for i,x in grouped.items()]
rep=[]
for s in m['sources']:
 if s['mode']!='dusk':continue
 q=np.load(base/(s['key']+'-visibility.npz'));D=q['distance'];I=q['objectId'];H,W=D.shape
 C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);K=np.asarray(s['intrinsicsNormalized']);layers=[]
 for name,X in points:
  # The same image can be a reference but cannot be its own independent vote.
  if name.startswith(str(s.get('photoId'))):continue
  v=X-C;cam=v@R.T;good=cam[:,2]>5;cam=cam[good];dist=np.linalg.norm(v[good],axis=1);uv=(cam[:,:2]/cam[:,2,None]*K[:2]+K[2:])*[W,H];xy=np.floor(uv).astype('i4')
  ok=(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H);idx=xy[ok,0]+W*xy[ok,1];z=np.full(W*H,np.inf,'f4');np.minimum.at(z,idx,dist[ok]);z=z.reshape(H,W)
  # Half-pixel stereo map sampling; cover neighboring source pixel only.
  z=minimum_filter(z,size=3);z[~np.isfinite(z)]=np.nan;layers.append(z)
 A=np.stack(layers);count=np.isfinite(A).sum(0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(A,axis=0)
 agree=(np.abs(A-med)<=np.maximum(20,med*.055)).sum(0);verified=(count>=2)&(agree>=2)&np.isfinite(med)
 source=np.asarray(Image.open(s['sourceFile']).convert('RGBA')).copy();h,w=source.shape[:2];sourceLo=np.asarray(Image.fromarray(source).resize((W,H),Image.Resampling.BOX));eligible=(I>0)&(sourceLo[...,3]>127);good=verified&eligible&(np.abs(D-med)<=np.maximum(45,med*.075));conflict=verified&eligible&~good
 # If modeled surface is different, keep 20% of source alpha; do not remove the geometry.
 weight=np.where(conflict,.20,np.where(good,1.,.83)).astype('f4');a=np.asarray(Image.fromarray(weight).resize((w,h),Image.Resampling.BILINEAR));source[...,3]=np.uint8(np.rint(source[...,3]*a));f=out/(s['key']+'-far-gated.png');Image.fromarray(source).save(f,compress_level=5);s['sourceFile']=str(f)
 rep.append({'key':s['key'],'eligiblePixels':int(eligible.sum()),'corroboratedPixels':int((verified&eligible).sum()),'consistentDepth':int(good.sum()),'contradiction':int(conflict.sum()),'independentReferenceMaps':len(layers)});print(rep[-1],flush=True)
(out/'manifest.json').write_text(json.dumps(m,indent=2));(out/'report.json').write_text(json.dumps({'sources':rep,'limits':'Native long-baseline stereo points; multi-reference projected depth confidence, source-specific occlusion remains uncertain. No heldout used.'},indent=2))
