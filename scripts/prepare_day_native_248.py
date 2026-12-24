"""Daytime skyline refinement candidate: public overcast sequence + four
owner-authorized wide-baseline training views, one owner color holdout and up to five
public entire-frame holdouts (four met the architecture-mask threshold). Current constrained geometry reuses existing
measured sky field, starts from old actual day colors by nearest 3D support.
Raw photos remain in private training package, never GitHub."""
import json,numpy as np,cv2,struct,shutil
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from photoreal_depth_detail import raster_depth
from photoreal_ply import import_ply,export_ply
cv2.setNumThreads(1)
out=Path('day-native-248');out.mkdir(exist_ok=True);src=Path('daytime-prepared/day');owner=Path('owner-day-native-private-248');old=Path('release230/Full-scene/shared-far-owner-day-warm.ply')
import_ply(old,out/'old-day.npz');d=np.load('far-native-v4/constrained-7500.npz');p={k:d[k].copy() for k in ['means','scales','quats','opacities','sh']};old=np.load(out/'old-day.npz');tree=cKDTree(old['means']);dist,idx=tree.query(p['means'],k=4,workers=3);weight=1/(dist+1.0);weight/=weight.sum(1,keepdims=True);daySH=np.sum(old['sh'][idx]*weight[:,:,None,None],axis=1);p['sh']=daySH.astype(np.float32)
np.savez_compressed(out/'initial.npz',**p,step=np.array(0));O=np.array(json.load(open('far-native-v4/manifest.json'))['worldOriginM'])
G=json.load(open('bund-progress/data/reconstruction/photoreal-daylight-and-rigid-georef.json'))['rigidAlignment']['results']['day'];W=np.array(G['worldFromRelativeModel']);pivot=np.array(G['pivotWorldM']);S=640;rows=[];Nw,Nh=1536,1152
for role in ['train','holdout']:
 for f in ['images','masks','sparse/0']:(out/role/f).mkdir(exist_ok=True,parents=True)
cs=[]
def emit(q,kind):
 role=q['role'];name=q['name'];Q=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.asarray(q['cameraWorldM'])
 if kind=='public':
  C=pivot+W@(C-pivot);Q=Q@W.T;K=np.array([[610.9115699,0,767.5],[0,610.9115699,575.5],[0,0,1]],np.float32);im=np.asarray(Image.open(src/role/'images'/name).convert('RGB'));mask=np.asarray(Image.open(src/role/'masks'/(Path(name).stem+'.png')).convert('L'))>128
 else:
  K=np.array(q['K'],np.float32);im=np.asarray(Image.open(owner/role/'images'/name).convert('RGB'));mask=np.asarray(Image.open(owner/role/'masks'/(name+'.png')).convert('L'))>128
 V=np.eye(4,dtype=np.float32);V[:3,:3]=Q;V[:3,3]=-Q@(C-O);ks=K.copy();ks[0]*=S/Nw;ks[1]*=S/Nh
 depth,sigma,a=raster_depth(p,(name,V,ks,None,None),S);base=(depth>140)&(depth<2400)&(a>.38)&(sigma<np.maximum(36,depth*.12));near=distance_transform_edt(~base)<14
 dmask=cv2.resize(np.uint8(mask),(S,S),interpolation=cv2.INTER_NEAREST)>0;rgb=cv2.resize(im,(S,S),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 if kind=='public':
  # Public overcast sky is bright low-chroma; exclude sky-like pixels near
  # uncertain silhouette and restrict to above the far bank (not walkway).
  yy,xx=np.indices((S,S));ray=np.stack([(xx-ks[0,2])/ks[0,0],(yy-ks[1,2])/ks[1,1],np.ones((S,S))],-1)@Q;ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
  sky=(rgb.mean(-1)>.66)&((rgb.max(-1)-rgb.min(-1))<.15)&(rgb[...,2]>rgb[...,0]-.04)
  use=dmask&near&~sky&(ray[...,1]>-.012)&(ray[...,0]>.25)
  # exclude known near lamp projections to avoid skyline copying
  for file in ['mapillary-route-lamps.json','mapillary-far-south-lamps.json','mapillary-next-south-lamps.json','mapillary-next-north-lamps.json','mapillary-490-south-lamps.json']:
   for lamp in json.load(open(Path('bund-progress/data/reconstruction')/file))['fixtures']:
    pos=np.array(lamp['centerWorldM']);pc=Q@(pos-C)
    if not 1<pc[2]<45:continue
    u=int(ks[0,0]*pc[0]/pc[2]+ks[0,2]);v=int(ks[1,1]*pc[1]/pc[2]+ks[1,2]);rad=max(2,int(ks[0,0]*.35/pc[2]));pole=Q@(pos-np.array([0,lamp['heightAboveFittedGroundM'],0])-C)
    mm=np.uint8(use);cv2.ellipse(mm,(u,v),(rad,max(rad,int(ks[1,1]*.45/pc[2]))),0,0,360,0,-1)
    if pole[2]>0:cv2.line(mm,(u,v),(int(ks[0,0]*pole[0]/pole[2]+ks[0,2]),int(ks[1,1]*pole[1]/pole[2]+ks[1,2])),0,max(2,int(ks[0,0]*.12/pc[2])))
    use=mm>0
 else:use=dmask&near
 use=cv2.erode(np.uint8(use)*255,np.ones((3,3),np.uint8))>0;mask2=cv2.resize(np.uint8(use)*255,(Nw,Nh),interpolation=cv2.INTER_NEAREST);mask2=cv2.erode(mask2,np.ones((3,3),np.uint8))
 if mask2.sum()/255<2000:return
 name=kind+'-'+Path(name).stem+'.jpg';Image.fromarray(im).save(out/role/'images'/name,quality=95,subsampling=0);Image.fromarray(mask2).save(out/role/'masks'/(Path(name).stem+'.png'))
 rot=Rotation.from_matrix(Q).as_quat()[[3,0,1,2]];rows.append({'name':name,'photoId':kind+'-'+str(q['photoId']),'role':role,'K':K.tolist(),'cameraWorldM':C.tolist(),'quatWXYZ':rot.tolist(),'translation':(-Q@(C-O)).tolist(),'size':[Nw,Nh],'maskPixels':int((mask2>128).sum()),'provenance':kind});print(kind,role,name,rows[-1]['maskPixels'],flush=True)
for kind,root in [('public',src),('owner',owner)]:
 for q in json.load(open(root/'manifest.json'))['views']:emit(q,kind)
# Variable camera intrinsics, standard binary COLMAP.
for role in ['train','holdout']:
 vv=[r for r in rows if r['role']==role];base=out/role/'sparse/0'
 with open(base/'cameras.bin','wb') as f:
  f.write(struct.pack('<Q',len(vv)))
  for i,r in enumerate(vv):
   K=np.asarray(r['K']);f.write(struct.pack('<iiQQ4d',i+1,1,Nw,Nh,K[0,0],K[1,1],K[0,2],K[1,2]))
 with open(base/'images.bin','wb') as f:
  f.write(struct.pack('<Q',len(vv)))
  for i,r in enumerate(vv):
   f.write(struct.pack('<i7di',i+1,*r['quatWXYZ'],*r['translation'],i+1));f.write(r['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
 if role=='train':export_ply(out/'initial.npz',out/'train/init.ply')
m={'source':'Public filipb CC BY-SA4.0 overcast sequence + owner-authorized private day photos; private training and evaluation only','worldOriginM':O.tolist(),'views':rows,'size':[Nw,Nh],'trainingViews':sum(r['role']=='train' for r in rows),'holdoutViews':sum(r['role']=='holdout' for r in rows),'initialGaussians':len(p['means']),'limits':'Daylight train-only architecture support masks constrained by existing geometry and actual image color, no new survey. Owner middle view excluded from color training but calibration used all five. Four public full-image holdouts met the threshold.'};json.dump(m,open(out/'manifest.json','w'),indent=2);print({k:v for k,v in m.items() if k!='views'},flush=True)
