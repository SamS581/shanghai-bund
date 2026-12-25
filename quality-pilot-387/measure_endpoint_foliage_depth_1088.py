"""Use actual multi-view stereo vegetation samples beyond both navigation
endpoints, not merely visual label volumes. Infer bounded crown support from
independent camera neighborhoods. No holdouts read, no exact tree identities."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');d=p/'endpoint-surface-1052';out=d/'foliage-depth-1088';out.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];plans=json.load(open(d/'plan-1052-private.json'))['plans'];rows=[];cv2.setNumThreads(1)
for direction,sign in [('north',-1),('south',1)]:
 S=np.asarray(plans[direction]['stationsM']);z0=S[0,0];dist=np.abs(S[:,0]-z0);P=[];cams=[];C=[q for q in poses if -60<sign*(q['cameraLocalM'][2]-z0)<3]
 for i,q in enumerate(C):
  id=q['id'];f=Path('capture/depth')/(id+'.npz')
  if not f.exists():continue
  D=np.load(f);h,w=D['shape'];idx=D['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.asarray(q['rotationCameraToWorld']).T*D['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lh,lw=L.shape;lab=L[np.clip(((v+.5)/h*lh).astype(int),0,lh-1),np.clip(((u+.5)/w*lw).astype(int),0,lw-1)];ds=(X[:,2]-z0)*sign;left=np.interp(ds,dist,S[:,1]);ground=np.interp(ds,dist,S[:,3]);rel=X[:,1]-ground;west=left-X[:,0]
  ok=(lab==8)&(D['agree']>=1)&(D['depth']<160)&(ds>1.5)&(ds<min(dist[-1],145))&(west>1.3)&(west<22)&(rel>2.1)&(rel<21)
  P.append(X[ok]);cams.append(np.full(ok.sum(),i,'i4'))
 P=np.concatenate(P);cams=np.concatenate(cams);pitch=.75;V=(np.unique(np.floor(P/pitch).astype('i4'),axis=0)+.5)*pitch;neighbors=cKDTree(P).query_ball_point(V,1.2);support=np.array([len(np.unique(cams[q])) for q in neighbors]);V=V[support>=3];support=support[support>=3];raw=len(V);veg=np.zeros(len(V),int);sky=np.zeros(len(V),int);seen=np.zeros(len(V),int)
 for q in C:
  Y=(V-q['cameraLocalM'])@np.asarray(q['rotationCameraToWorld']);dd=np.linalg.norm(Y,axis=1);lon=np.mod(np.arctan2(Y[:,0],-Y[:,2])/(2*np.pi),1.);lat=.5-np.arcsin(np.clip(Y[:,1]/np.maximum(dd,1e-6),-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));lh,lw=L.shape;sem=L[np.clip((lat*lh).astype(int),0,lh-1),(lon*lw).astype(int)%lw];ok=dd<155;veg+=ok&(sem==8);sky+=ok&(sem==10);seen+=ok
 keep=(veg>=3)&(sky<=1)&(seen>=3);V=V[keep];support=support[keep];veg=veg[keep];sky=sky[keep];np.savez_compressed(out/(direction+'-crown-voxels-1088-private.npz'),positions=V,support=support,vegViews=veg,skyContradictions=sky,rawPositions=P)
 rows.append({'direction':direction,'trainingCameras':len(C),'rawStereoVegetationPoints':len(P),'supportedBeforeSemanticGate':raw,'qualifiedVoxelCenters':len(V),'pitchM':pitch,'medianIndependentCameraSupport':float(np.median(support)) if len(V) else None,'maxStationDistanceM':float(np.max(np.abs(V[:,2]-z0))) if len(V) else None});print(rows[-1],flush=True)
 # private top-down visual diagnostic; same world-meter coordinate frame.
 if len(V):
  I=Image.new('RGB',(1000,500),'#25313c');dr=ImageDraw.Draw(I);X=V[:,0];Z=np.abs(V[:,2]-z0);sx=900/max(10,np.max(Z));x0=float(np.min(X))-3;sy=420/max(10,np.max(X)-x0+2)
  for a,b,c in zip(Z,X,support):
   u=40+a*sx;v=30+(b-x0)*sy;dr.ellipse((u-2,v-2,u+2,v+2),fill=(50,min(255,70+int(c)*23),120))
  dr.text((12,8),direction+' | supported foliage voxels, longitudinal distance x lateral position',fill='white');I.save(out/(direction+'-proof-1088-private.jpg'),quality=94)
(out/'report-1088-public.json').write_text(json.dumps({'rows':rows,'limits':'Measured stereo points within estimated exterior planting strip; independent source camera neighborhoods and semantic gating. Exact botanical crowns and leaf geometry not measured, no new navigation.'},indent=2))
