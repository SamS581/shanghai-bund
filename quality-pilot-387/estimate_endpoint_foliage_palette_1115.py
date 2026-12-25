"""Measure dusk colors for stereo-supported modeled crown voxels from TRAIN
photographs, matching actual stereo samples inside a 1.2 m radius. One
median per independent camera; then robust across-camera color. These are
observed radiance (not exact physical albedo), no heldout data used."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');d=p/'endpoint-surface-1052';s=d/'foliage-depth-1088';out=d/'foliage-palette-1115';out.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];plans=json.load(open(d/'plan-1052-private.json'))['plans'];rows=[];cv2.setNumThreads(1)
for direction,sign in [('north',-1),('south',1)]:
 D0=np.load(s/(direction+'-crown-voxels-1088-private.npz'));V=D0['positions'];S=np.asarray(plans[direction]['stationsM']);z0=S[0,0];dist=np.abs(S[:,0]-z0);C=[q for q in poses if -60<sign*(q['cameraLocalM'][2]-z0)<3];cs=[]
 for i,q in enumerate(C):
  id=q['id'];f=Path('capture/depth')/(id+'.npz');row=np.full((len(V),3),np.nan,'f4')
  if not f.exists():cs.append(row);continue
  D=np.load(f);h,w=D['shape'];idx=D['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi
  ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.asarray(q['rotationCameraToWorld']).T*D['depth'][:,None]+q['cameraLocalM']
  L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lh,lw=L.shape;lab=L[np.clip(((v+.5)/h*lh).astype(int),0,lh-1),np.clip(((u+.5)/w*lw).astype(int),0,lw-1)]
  ds=(X[:,2]-z0)*sign;left=np.interp(ds,dist,S[:,1]);ground=np.interp(ds,dist,S[:,3]);rel=X[:,1]-ground;west=left-X[:,0]
  ok=(lab==8)&(D['agree']>=1)&(D['depth']<160)&(ds>1.5)&(ds<min(dist[-1],145))&(west>1.3)&(west<22)&(rel>2.1)&(rel<21)
  if not ok.any():cs.append(row);continue
  im=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'),'f4')/255.;ih,iw=im.shape[:2];rgb=im[np.clip(((v[ok]+.5)/h*ih).astype(int),0,ih-1),np.clip(((u[ok]+.5)/w*iw).astype(int),0,iw-1)]
  points=X[ok];ix=cKDTree(points).query_ball_point(V,1.2)
  for j,a in enumerate(ix):
   if a:row[j]=np.median(rgb[a],axis=0)
  cs.append(row)
 cs=np.stack(cs);support=np.isfinite(cs[:,:,0]).sum(0);rgb=np.nanmedian(cs,axis=0);dev=np.nanmedian(np.abs(cs-rgb[None]),axis=(0,2));keep=(support>=3)&np.isfinite(rgb).all(1)&(dev<.13)
 print(direction,len(V),int(keep.sum()),np.median(rgb[keep],axis=0),flush=True)
 np.savez_compressed(out/(direction+'-palette-1115-private.npz'),positions=V,rgb=rgb,support=support,dispersion=dev,qualified=keep)
 rows.append({'direction':direction,'voxels':len(V),'qualified':int(keep.sum()),'medianRGB':np.median(rgb[keep],axis=0).tolist(),'medianCameraSupport':float(np.median(support[keep])),'medianAbsoluteDispersion':float(np.median(dev[keep]))})
 # Private palette evidence, color shown directly without albedo conversion.
 im=Image.new('RGB',(1000,500),'#202124');dr=ImageDraw.Draw(im);Z=np.abs(V[:,2]-z0);Y=V[:,1]
 for a,b,c,k in zip(Z,Y,rgb,keep):
  if k:
   u=35+float(a)*920/max(10,float(Z.max()));v=460-float(b)*400/max(10,float(Y.max()));dr.ellipse((u-2,v-2,u+2,v+2),fill=tuple((np.clip(c,0,1)*255).astype(int)))
 dr.text((15,12),direction+' | actual training color at corroborated crown positions',fill='white');im.save(out/(direction+'-proof-1115-private.jpg'),quality=94)
(out/'report-1115-public.json').write_text(json.dumps({'rows':rows,'limits':'Training-only photographic dusk radiance, not calibrated reflectance. Actual labelled stereo matches within 1.2m of corroborated voxels, camera-balanced median, >=3 independent viewpoints and color agreement. No exact leaf identity or filled invisible geometry.'},indent=2))
