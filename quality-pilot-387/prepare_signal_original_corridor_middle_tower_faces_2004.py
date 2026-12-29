"""Fit four visually bounded vertical building fronts from training-only
triangulated feature tracks and source anchor outline marks. Robust plane
fit rejects implausible viewing-tangent normal and requires spatial support.
Source native colors sampled on fixed planar geometry; no holdout texture.
Unknown detail filled with clearly identified anchor-only colors only where
at least three independent source silhouettes corroborate the surface.
"""
import io,json,zipfile,warnings
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import Delaunay
from scipy.ndimage import gaussian_filter,distance_transform_edt
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route')
Q=json.load(open(R/'original-corridor-middle-tower-face-marks-private.json'));C=json.load(open(R/'original-corridor-middle-pudong-train-cameras-private.json'));D=json.load(open(R/'original-corridor-middle-pudong-tracks-private.json'));assert all(q['part']=='train'for q in C);anchor=next(q for q in C if q['row']==83);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);p=B@np.asarray(anchor['cameraLocalM']);A=np.asarray(anchor['cameraFrame']);f=float(anchor['focalPx']);pr=np.asarray(anchor['principal']);W=np.array([q['world']for q in D]);v=(W-p)@B@A.T;xy=pr+f*v[:,:2]/v[:,2:];rng=np.random.default_rng(42);Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];native={}
verified=json.load(open(R/'CP1270-native-source-verification-private.json'));assert verified['manifestsMatch'] and verified['roleDisjoint'] and verified['trainingCount']==144
for file in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'}
results=[];sheet=Image.new('RGB',(960,210*len(Q)),'#222');draw=ImageDraw.Draw(sheet)
for k,q in enumerate(Q):
 box=q['fitBox'];poly=np.asarray(q['polygon'],float);x0,x1,y0,y1=box;idx=np.flatnonzero((xy[:,0]>x0)&(xy[:,0]<x1)&(xy[:,1]>y0)&(xy[:,1]<y1));w=W[idx];view=(p[:2]-w[:,:2].mean(0));view/=np.linalg.norm(view);best=None
 for i,j in [rng.choice(len(w),2,replace=False)for _ in range(1200)]:
  u=w[j,:2]-w[i,:2];length=np.linalg.norm(u)
  if length<4:continue
  normal=np.array([-u[1],u[0]])/length
  if abs(normal@view)<.65:continue
  err=abs((w[:,:2]-w[i,:2])@normal);inl=err<7;
  if inl.sum()==0:continue
  score=(int(inl.sum()),-float(np.median(err[inl])))
  if best is None or score>best[0]:best=(score,inl,normal,w[i,:2])
 if not best or best[0][0]<6:continue
 inl=best[1];co=np.median(w[inl,:2],axis=0);_,_,vh=np.linalg.svd(w[inl,:2]-co,full_matrices=False);normal=vh[-1];
 if abs(normal@view)<.65:normal=best[2]
 if normal@view<0:normal=-normal
 pp=float(np.median(w[inl,:2]@normal));errs=abs(w[inl,:2]@normal-pp);span=np.ptp(w[inl],axis=0);assert np.median(errs)<7
 def world(a):
  rr=np.c_[(a-pr)/f,np.ones(len(a))]@A@B.T;t=(pp-p[:2]@normal)/(rr[:,:2]@normal);assert np.all(t>0);return p+rr*t[:,None]
 verts=world(poly);lo=poly.min(0);hi=poly.max(0);nx=int(np.ceil((hi[0]-lo[0])*5));ny=int(np.ceil((hi[1]-lo[1])*5));assert 20<nx<1024 and 20<ny<1024
 gx,gy=np.meshgrid(lo[0]+(np.arange(nx)+.5)/nx*(hi[0]-lo[0]),lo[1]+(np.arange(ny)+.5)/ny*(hi[1]-lo[1]));pix=np.stack([gx,gy],-1);mask=np.zeros((ny,nx),np.uint8);cv2.fillPoly(mask,[np.rint((poly-lo)/(hi-lo)*np.array([nx,ny])).astype(np.int32)],1);active=mask.astype(bool);xyz=world(pix.reshape(-1,2)).reshape(ny,nx,3);P0=xyz[...,[0,2,1]]*[1,1,-1];cols=[];gates=[];dists=[]
 for cam in C:
  row=cam['row'];po=poses[row];assert po['role']=='train';id=str(po['id']);bgr=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),dtype=np.uint8),cv2.IMREAD_COLOR);lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));ray=P0-np.asarray(po['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=dist[...,None];local=ray@np.asarray(po['rotationCameraToWorld']);s=np.arctan2(-local[...,0],local[...,2])/(2*np.pi)+.5;t=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi
  rgb=cv2.remap(bgr,(s*7680-.5).astype(np.float32),np.clip(t*3840-.5,0,3839).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].copy();del bgr
  lh,lw=lab.shape;sem=lab[np.clip((t*lh).astype(int),0,lh-1),np.minimum((s%1*lw).astype(int),lw-1)];ok=active&np.isin(sem,(2,6))&(dist>75.);cols.append(rgb);gates.append(ok);dists.append(dist)
 T=np.stack(cols);Q0=np.stack(gates);DD=np.stack(dists);A0=T.astype(np.float32)/255
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q0[...,None],A0,np.nan),axis=0)
 diff=np.mean(abs(A0-med),-1);ok=Q0&(diff<.085);good=(ok.sum(0)>=3)&active;shape=(Q0.sum(0)>=3)&active;nearest=np.argmin(np.where(ok,DD+200*diff,np.inf),axis=0);bestcol=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];ai=next(i for i,c in enumerate(C)if c['row']==83);anchorok=Q0[ai]&shape;fill=shape&~good&anchorok;texture=np.where(good[...,None],bestcol,T[ai]);visible=good|fill
 frac=float(visible.sum()/active.sum());gfrac=float(good.sum()/active.sum());selected=bool(frac>=.72 and gfrac>=.28 and span[2]>15 and int(inl.sum())>=10);print(q['name'],'inliers',int(inl.sum()),'median',float(np.median(errs)),'visible',frac,'strict',gfrac,'selected',selected,flush=True)
 if not visible.any():continue
 ind=distance_transform_edt(~visible,return_distances=False,return_indices=True);texture[~visible]=texture[ind[0][~visible],ind[1][~visible]];stem='original-corridor-middle-tower-face-'+q['name'];Image.fromarray(texture).save(R/(stem+'-atlas-private.jpg'),quality=96,subsampling=0);Image.fromarray(np.uint8(gaussian_filter(visible.astype(np.float32),.75)*255)).save(R/(stem+'-mask-private.png'))
 uv=np.c_[(poly[:,0]-lo[0])/(hi[0]-lo[0]),1-(poly[:,1]-lo[1])/(hi[1]-lo[1])];results.append(dict(name=q['name'],vertices=verts.tolist(),uv=uv.tolist(),inlierTracks=int(inl.sum()),candidateTracks=len(w),medianPlaneResidualM=float(np.median(errs)),trackHeightSpanM=float(span[2]),texturePixels=[nx,ny],strictCorroboratedPixels=int(good.sum()),anchorSilhouettePixels=int(fill.sum()),visibleFraction=frac,strictFraction=gfrac,selected=selected,atlas=stem+'-atlas-private.jpg',mask=stem+'-mask-private.png',limits='Fixed inferred front plane through robust triangulated architectural tracks, manually bounded source training outline. Source color multiview agreement and separate anchor-only appearance within corroborated silhouettes. No measured side/roof surfaces or daylight appearance claim. Selected flag means training preparation gates met, not actual render selection.'))
 im=Image.fromarray(texture);im.thumbnail((450,185));sheet.paste(im,(0,k*210+20));m=Image.fromarray(np.uint8(visible*255));m.thumbnail((450,185));sheet.paste(m,(480,k*210+20));draw.text((3,k*210+2),f"{q['name']} {frac:.1%} visible, {gfrac:.1%} strict",fill='white')
# Corresponding training-anchor polygons are removed from the previous
# irregular grid alpha, not any unrelated scene geometry. Retain the prior mask.
prior=np.array(Image.open(R/'original-corridor-middle-pudong-skyline-anchor-mask-private.png').convert('L'));hole=np.zeros(prior.shape,np.uint8);selected={q['name']for q in results if q['selected']}
for q in Q:
 if q['name'] in selected:
  xy0=np.asarray(q['polygon'],float)*np.array([prior.shape[1]/1100.,prior.shape[0]/410.]);cv2.fillPoly(hole,[np.rint(xy0).astype(np.int32)],255)
prior[hole>0]=0;Image.fromarray(prior).save(R/'original-corridor-middle-pudong-skyline-anchor-tower-hole-mask-private.png')
(R/'original-corridor-middle-tower-face-prep-private.json').write_text(json.dumps(results,indent=2));sheet.save(R/'original-corridor-middle-tower-face-review-private.jpg',quality=92);print('qualified',sum(x['selected']for x in results),'of',len(results),'strict pixels',sum(x['strictCorroboratedPixels']for x in results),flush=True)

