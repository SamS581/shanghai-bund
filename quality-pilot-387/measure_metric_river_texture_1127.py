"""Metric river texture characterization from original TRAIN panoramas.

Backproject near-water appearance onto the existing assumed Y=-5.55m physical
river plane, using exact native calibrated camera pose and conservative
road-like water labels. Require actual native source resolution in both
world axes; do not treat stretched interpolation as water detail. These are
radiance correlation scales of moving ripples, not measured wave heights,
bathymetry or persistent texture. No holdouts, no reuse of moving image.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,minimum_filter
p=Path('quality-pilot-387');out=p/'metric-river-1127';out.mkdir(exist_ok=True);cv2.setNumThreads(1)
pose=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];pose=sorted(pose,key=lambda q:q['cameraLocalM'][2])
pose=[pose[i] for i in np.unique(np.rint(np.linspace(0,len(pose)-1,12)).astype(int))]
pitch=.15;water=-5.55;dx,dz=np.meshgrid(np.arange(19.,39.,pitch),np.arange(-10.,10.,pitch));rows=[];proof=Image.new('RGB',(760,((len(pose)+2)//3)*245),'#222');dr=ImageDraw.Draw(proof)
for j,q in enumerate(pose):
 C=np.asarray(q['cameraLocalM'],'f8');P=np.stack([C[0]+dx,np.full_like(dx,water),C[2]+dz],-1);r=(P-C)@np.asarray(q['rotationCameraToWorld']);dist=np.linalg.norm(r,axis=-1);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(r[...,1]/dist,-1,1))/np.pi
 sid=q['id'];I=np.asarray(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'));H,W=I.shape[:2];xx=(u*W-.5).astype('f4');yy=(v*H-.5).astype('f4');rgb=cv2.remap(I,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));lh,lw=L.shape;lab=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw]
 # 0 is the conservative label used by existing water source extraction.
 # Require a known near-water ray, adequate native sampling at each grid
 # step and no foreground label. The chosen rectangle is east of promenade.
 def scale(axis):
  a=np.gradient(xx,axis=axis);a=np.minimum(abs(a),W-abs(a));b=np.gradient(yy,axis=axis);return np.sqrt(a*a+b*b)
 sx,sz=scale(1),scale(0);valid=(lab==0)&(sx>=1.0)&(sz>=1.0)&(dist<45);valid=minimum_filter(valid.astype('u1'),size=3)>0
 gray=rgb.astype('f4')@np.array([.2126,.7152,.0722],'f4')/255.;# diffuse broad reflection gradient removed, no texture inpainting
 low=gaussian_filter(gray*valid,4)/np.maximum(gaussian_filter(valid.astype('f4'),4),.001);hp=gray-low
 def ac(axis):
  vals=[]
  for k in range(1,16):
   a=(slice(None),slice(k,None)) if axis==1 else (slice(k,None),slice(None));b=(slice(None),slice(None,-k)) if axis==1 else (slice(None,-k),slice(None));m=valid[a]&valid[b]
   if m.sum()<300:vals.append(None);continue
   u=hp[a][m];v=hp[b][m];u-=u.mean();v-=v.mean();vals.append(float((u*v).mean()/max(np.sqrt((u*u).mean()*(v*v).mean()),1e-8)))
  positive=[]
  for k in vals:
   if k is None or k<=0:break
   positive.append(k)
  return vals,float(pitch*(1+sum(positive)))
 if valid.sum()>=1000:
  a,Lx=ac(1);b,Lz=ac(0);rows.append({'stationM':float(C[2]),'metricSamples':int(valid.sum()),'meterPitch':pitch,'sourcePixelsPerStepMedianAcross':float(np.median(sx[valid])),'sourcePixelsPerStepMedianAlong':float(np.median(sz[valid])),'crossRiverPositiveCorrelationM':Lx,'alongshorePositiveCorrelationM':Lz,'ratioAlongToCross':Lz/Lx,'highpassStd':float(hp[valid].std()),'crossAC':a,'alongAC':b})
  print(rows[-1]['stationM'],Lx,Lz,rows[-1]['metricSamples'],flush=True)
 x=(j%3)*253;y=(j//3)*245;a=rgb.copy();a[~valid]=(a[~valid]*.18).astype('u1');proof.paste(Image.fromarray(a).resize((253,218)),(x,y));dr.text((x+5,y+222),f'{C[2]:.1f}m | valid {int(valid.sum())}',fill='white')
proof.save(out/'proof-1127-private.jpg',quality=94)
rep={'rows':rows,'trainingViewsTested':len(pose),'qualifyingViews':len(rows),'assumedWaterY':water,'medianCrossCorrM':float(np.median([q['crossRiverPositiveCorrelationM'] for q in rows])) if rows else None,'medianAlongCorrM':float(np.median([q['alongshorePositiveCorrelationM'] for q in rows])) if rows else None,'medianRatioAlongToCross':float(np.median([q['ratioAlongToCross'] for q in rows])) if rows else None,'limits':'Near-water photographed radiance correlation with native-resolution qualification and approximate water plane. Dynamic specular water, no exact wavelength or reflection state; source-only, no heldouts.'};(out/'report-1127-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='rows'},flush=True)
