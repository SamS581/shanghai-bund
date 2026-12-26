"""Fallback for lower street plaza visual crowd where stereo cannot
corroborate sidewalk elevations: mapped road exclusion, approximate road
grade, source semantic density with occlusion screening. Explicitly
estimated population and pavement grade; exact current mesh ray contact
required before rendering. Separate from upper walking navigation."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'lower-street-crowd-1189';cv2.setNumThreads(1)
a=np.load(d/'lower-ground-1189-private.npz');Z=a['Z'];X=a['X'];L=a['L'];shape=X.shape
D=json.load(open(p/'road-route-812/mapped-812-private.json'));road=np.array([[q['station'],*max(q['intervals'],key=lambda x:x[1]-x[0])] for q in D]);lo=np.interp(Z,road[:,0],road[:,1]);hi=np.interp(Z,road[:,0],road[:,2]);gy=np.interp(Z,road[:,0],road[:,3])
# Between the mapped carriageway and elevated promenade only. Allow broad
# plazas, not road or the retaining/planting border. Road Y uncertain.
allowed=(X>hi[:,None]+1.8)&(X<L[:,None]-2.5)&(Z[:,None]>road[0,0])&(Z[:,None]<road[-1,0]);Y=np.broadcast_to(gy[:,None]+.12,shape).copy()
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];hits=np.zeros((*shape,3),np.int32);elig=np.zeros_like(hits);footWalk=np.zeros(shape,np.uint16);footRoad=np.zeros_like(footWalk);footEligible=np.zeros_like(footWalk);views=np.zeros_like(footWalk)
for k,q in enumerate(poses):
 C=np.asarray(q['cameraLocalM']);rows=np.flatnonzero(abs(Z-C[2])<50)
 if not len(rows):continue
 zz=np.broadcast_to(Z[rows,None,None],(len(rows),shape[1],4));xx=np.broadcast_to(X[rows,:,None],zz.shape);yy=Y[rows,:,None]+np.array([.10,.60,1.04,1.50]);P=np.stack([xx,yy,zz],-1);v=P-C;dist=np.linalg.norm(v,axis=-1);r=v@np.asarray(q['rotationCameraToWorld']);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(r[...,1]/np.maximum(dist,1e-6),-1,1))/np.pi
 sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape;cls=lab[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w];ok=(dist>4)&(dist<52)&allowed[rows,:,None]
 dp=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=dp['shape'];raw=np.full((dh,dw),1e5,'f4');valid=(dp['agree']>=2)&(dp['depth']>1);raw.ravel()[dp['index'][valid]]=dp['depth'][valid];close=cv2.erode(raw,np.ones((3,3),np.uint8));near=close[np.clip((v*dh).astype(int),0,dh-1),(u*dw).astype(int)%dw];ok&=((near+1.4>=dist)|np.isin(cls,[11,12]))
 footEligible[rows]+=ok[:,:,0];footWalk[rows]+=ok[:,:,0]&np.isin(cls[:,:,0],[1,11,12]);footRoad[rows]+=ok[:,:,0]&(cls[:,:,0]==0)
 elig[rows]+=ok[:,:,1:];hits[rows]+=ok[:,:,1:]&np.isin(cls[:,:,1:],[11,12]);views[rows]+=np.any(ok[:,:,1:],axis=-1)
 if k%24==0:print('1190',k,flush=True)
P=hits.sum(-1)/np.maximum(elig.sum(-1),1);S=gaussian_filter(P,(1.5,.65),mode='nearest');G=allowed&(views>=5)&(footWalk>=3)&(footWalk>=footRoad*1.35)&(footWalk>=.25*footEligible)&(S>.035)
np.savez_compressed(d/'mapped-lower-1190-private.npz',Z=Z,X=X,Y=Y,good=G,occupancy=S,footWalk=footWalk,footRoad=footRoad,semanticViews=views,roadEast=hi,L=L)
r={'trainingCameras':len(poses),'eligibleMappedPlazaCells':int(allowed.sum()),'semanticSupportedCandidateCells':int(G.sum()),'approxAreaM2':float(G.sum()*.8*.75),'medianPersonClassCoverage':float(np.median(S[G])) if G.any() else None,'medianSupportingSemanticViews':float(np.median(views[G])) if G.any() else None,'limits':'Mapped carriageway exclusion, inferred continuous lower plaza grade from road. 1189 stereo test did not produce sufficient independently corroborated sidewalk cells. Anonymous person occupancy with source semantic support, not metric ground truth; actual physical scene contact, fixture clearance and holdout projected coverage are required.'};(d/'mapped-lower-1190-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
c=np.zeros((*shape,3),np.uint8)+25;val=np.clip(S/.4,0,1);c[G]=np.stack([255*val,180*val,255*(1-val)],axis=-1)[G].astype('u1');im=Image.fromarray(c.transpose(1,0,2)).resize((1440,440),Image.Resampling.NEAREST);proof=Image.new('RGB',(1490,480),'#222');proof.paste(im,(25,25));dr=ImageDraw.Draw(proof);dr.text((5,6),'Estimated lower plaza, source semantic support, mapped road excluded (not measured sidewalk depth)',fill='white');proof.save(d/'mapped-lower-1190-proof-private.jpg',quality=94)
