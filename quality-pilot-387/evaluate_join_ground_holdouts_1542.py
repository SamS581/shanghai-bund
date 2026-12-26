"""Whole holdout photo static ground comparison near old/new join.
Fixed plane and atlas, no tuning after reserve pixels opened.
Five new and two old predeclared photos within 10m of training cameras;
use model only as evaluation mask for new reserve photos."""
from pathlib import Path
import json,cv2,numpy as np,time
import onnxruntime as ort
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-ground-atlas-1541';E=D/'heldout-1542';E.mkdir(exist_ok=True)
# Reuse camera-space segmentation geometry, not training/holdout data.
prefix=(Path('quality-pilot-387')/'mask_join_training_1519.py').read_text().split('rows=[]')[0];exec(compile(prefix,'mask_setup','exec'))
# W,H views model loaded; reset report location.
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-ground-atlas-1541';E=D/'heldout-1542';a=json.load(open(D/'join-ground-atlas-1541-public.json'));base=np.array(a['planeOriginXZ']);plane=np.array(a['planeABC']);origin=np.array(a['originXZ']);pitch=a['pitchM'];A=cv2.imread(str(D/'join-ground-dusk-atlas.png'),-1).astype('f4')/255.;Ad=cv2.imread(str(P/'west-join-ground-atlas-1539/join-ground-dusk-atlas.png'),-1).astype('f4')/255.;z=np.load(P/'west-join-depth-1522/sweep-cross-supported-private.npz');C=z['C'];R=z['R'];path=C[:,[0,2]]
cam=json.load(open(P/'west-join-feature-refine-1513/camera-list-1513-private.json'));trainIDs={q['id']for q in cam};raw=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));old=json.load(open('capture/poses.json'))['poses'];rr=[]
for q in raw:
 if q['role']!='appearance-reserve' or q['sequence']=='r2KyS04ZVvRltxAJsOonIe':continue
 c=np.array(q['candidateCameraLocalM'],float)
 if np.isfinite(c).all()and np.linalg.norm(path-c[[0,2]],axis=1).min()<10:rr.append((q['id'],False,c,np.array(q['rotationCameraToWorld'])))
for q in old:
 if q['role']!='holdout':continue
 c=np.array(q['cameraLocalM'])
 if np.linalg.norm(path-c[[0,2]],axis=1).min()<10:rr.append((q['id'],True,c,np.array(q['rotationCameraToWorld'])))
assert len(rr)==7 and not(set(q[0]for q in rr)&trainIDs)
(E/'predeclared-holdouts-1542-private.json').write_text(json.dumps([q[0]for q in rr]))
def srcimg(id,old,held=False):
 f=Path('native-route-'+('holdout'if held else 'train'))/(id+'.jpg')if old else files[id];im=cv2.imread(str(f),cv2.IMREAD_REDUCED_COLOR_4);assert im is not None;return im
def project(P0,C0,R0,W0,H0):
 q=(P0-C0)@R0;dep=np.linalg.norm(q,axis=-1);x=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W0/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(dep,1e-8),-1,1))/np.pi)*H0-.5).astype('f4');return x,y,dep
med=np.median(A[A[...,3]>.5,:3],axis=0);rows=[]
for i,(id,isold,co,ro) in enumerate(rr):
 im=srcimg(id,isold,True);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
 if isold:
  l=cv2.imread(str(Path('capture/holdout')/(id+'-labels.png')),0);l=cv2.resize(l,(W,H),interpolation=cv2.INTER_NEAREST);good=l<2
 else:
  scores=np.zeros((19,H,W),'f4');weight=np.zeros((H,W),'f4')
  for sx,sy,px,py,w in views:
   patch=cv2.remap(im,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);x=(patch[:,:,::-1].astype('f4')/255.-mu)/std;log=m.run(None,{inp:x.transpose(2,0,1)[None]})[0][0];log-=log.max(0);prob=np.exp(log);prob/=prob.sum(0)
   for k in range(19):
    scores[k]+=cv2.remap(cv2.resize(prob[k],(N,N),interpolation=cv2.INTER_LINEAR),px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*w
   weight+=w
  lab=scores.argmax(0);conf=scores.max(0)/np.maximum(weight,1e-6);bad=cv2.dilate(((lab>=11)&(lab<=18)).astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0;good=(lab<2)&(conf>.43)&(~bad)&(weight>.01)
 U=RAY@ro.T
 # Ray-plane analytic intersection, unchanged from train-only fit.
 numerator=plane[0]*(co[0]-base[0])+plane[1]*(co[2]-base[1])+plane[2]-co[1];den=U[...,1]-plane[0]*U[...,0]-plane[1]*U[...,2];dist=numerator/np.minimum(den,-1e-6);xyz=co+U*dist[...,None]
 u=((xyz[...,0]-origin[0])/pitch-.5).astype('f4');v=((xyz[...,2]-origin[1])/pitch-.5).astype('f4');at=cv2.remap(A,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);ad=cv2.remap(Ad,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 i0=int(np.argmin(np.linalg.norm(path-co[[0,2]],axis=1)));b=srcimg(cam[i0]['id'],cam[i0]['old']);bh,bw=b.shape[:2];xx,yy,dep=project(xyz,C[i0],R[i0],bw,bh);nearest=cv2.remap(b,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;source=im.astype('f4')/255.
 good&=(den<-.05)&(dist>2)&(dist<14)&(dep<16)
 ok=good&(at[...,3]>.98);okd=ok&(ad[...,3]>.98)
 e=np.abs(at[...,:3]-source).mean(-1);en=np.abs(nearest-source).mean(-1);ef=np.abs(source-med).mean(-1)
 def mean(q):return float(q.mean())if q.size else None
 row={'oldHoldout':isold,'eligibleGroundPixels':int(good.sum()),'atlasPixels':int(ok.sum()),'depthCorroboratedPixels':int(okd.sum()),'atlasMAE':mean(e[ok]),'nearestMAE':mean(en[ok]),'fixedColorMAE':mean(ef[ok]),'depthSubsetAtlasMAE':mean(e[okd]),'depthSubsetNearestMAE':mean(en[okd])};rows.append(row);print(row,flush=True)
 q0=np.where(ok[...,None],nearest,.18);q1=np.where(ok[...,None],at[...,:3],.18);cv2.imwrite(str(E/f'holdout-{i:02d}-projection-private.jpg'),np.clip(np.concatenate([source,q0,q1],axis=1)*255,0,255).astype('u1'))
valid=[q for q in rows if q['atlasPixels']>=150];w=[q['atlasPixels']for q in valid];dv=[q for q in rows if q['depthCorroboratedPixels']>=100];wd=[q['depthCorroboratedPixels']for q in dv]
rep={'wholePhotoHoldoutViews':len(rows),'newReserveViews':sum(not x['oldHoldout']for x in rows),'qualifiedViews':len(valid),'eligibleStaticPixels':sum(q['eligibleGroundPixels']for q in rows),'atlasPixels':sum(q['atlasPixels']for q in rows),'meanAtlasMAE':float(np.average([q['atlasMAE']for q in valid],weights=w)),'meanNearestMAE':float(np.average([q['nearestMAE']for q in valid],weights=w)),'meanFixedColorMAE':float(np.average([q['fixedColorMAE']for q in valid],weights=w)),'depthSubsetQualifyingViews':len(dv),'depthSubsetAtlasMAE':float(np.average([q['depthSubsetAtlasMAE']for q in dv],weights=wd))if dv else None,'depthSubsetNearestMAE':float(np.average([q['depthSubsetNearestMAE']for q in dv],weights=wd))if dv else None,'rows':rows,'limits':'Whole-photo reserved test of fixed plane atlas, semantic mask imperfect, no alignment or appearance training after opening reserve. Not a normal walking-height physical render.'}
(E/'heldout-1542-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
