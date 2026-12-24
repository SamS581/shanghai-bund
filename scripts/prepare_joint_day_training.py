"""Prepare a bounded daylight joint refinement from private owner training
photos and independent licensed local panorama camera sequence. Train-only
geometry-conditioned skyline masks; whole-image holdouts remain excluded."""
import argparse,json,struct,shutil
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod
def main():
 p=argparse.ArgumentParser();p.add_argument('owner',type=Path);p.add_argument('local',type=Path);p.add_argument('rigid',type=Path);p.add_argument('prior',type=Path);p.add_argument('warmstart',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(3);cv2.setNumThreads(1);O=np.array(json.load(open(a.farManifest))['worldOriginM']);folder=a.out/'train';sp=folder/'sparse/0'
 for q in [folder/'images',folder/'masks',sp]:q.mkdir(parents=True,exist_ok=True)
 prior,_=base.load(a.prior,'cpu');D={k:v.detach().numpy() for k,v in prior.items()};views=[];roles=json.load(open(a.owner/'manifest.json'))['views'];g=json.load(open(a.rigid))['results']['day'];W=np.array(g['worldFromRelativeModel']);pivot=np.array(g['pivotWorldM']);local=json.load(open(a.local/'manifest.json'));cam=np.loadtxt(a.local/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0];width,height=map(int,cam[2:4]);fx,fy,cx,cy=map(float,cam[4:8]);K0=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],np.float32)
 for v in roles:
  if v['role']!='train':continue
  R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.array(v['cameraWorldM']);name=v['name'];mask=a.owner/'train/masks'/(name+'.png');shutil.copyfile(a.owner/'train/images'/name,folder/'images'/name);shutil.copyfile(mask,folder/'masks'/(name+'.png'));views.append(dict(name=name,group='owner',quatWXYZ=v['quatWXYZ'],translation=(-R@(C-O)).tolist(),cameraWorldM=C.tolist(),K=v['K'],size=v['size'],maskPixels=int(np.count_nonzero(np.array(Image.open(mask))))))
 for v in local['views']:
  if v['role']!='train':continue
  R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix()@W.T;C=pivot+W@(np.array(v['cameraWorldM'])-pivot)
  if R[2,0]<.55:continue
  S=512;K=np.array([[fx*S/width,0,(cx+.5)*S/width-.5],[0,fy*S/height,(cy+.5)*S/height-.5],[0,0,1]],np.float32);V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=-R@(C-O);row=(v['name'],V,K,None,None,{})
  depth,sigma,alpha=mod.raster_depth(D,row,S);good=(alpha>.73)&(depth>180)&(depth<2300)&(sigma<np.maximum(20,depth*.05))
  # Tight expected silhouette, less likely to fit non-architecture; use
  # a one-pixel erosion to avoid adding bright sky pixels around outline.
  good=cv2.erode(good.astype(np.uint8),np.ones((3,3),np.uint8))
  name='local-'+v['name'];mp=a.local/'train/masks'/(Path(v['name']).stem+'.png');mk=np.array(Image.open(mp).convert('L'))>128;mask=cv2.resize(good,(width,height),interpolation=cv2.INTER_NEAREST)>0;mask&=mk
  if mask.sum()<5000:continue
  shutil.copyfile(a.local/'train/images'/v['name'],folder/'images'/name);Image.fromarray(np.uint8(mask)*255).save(folder/'masks'/(name+'.png'));views.append(dict(name=name,group='local',quatWXYZ=Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist(),translation=V[:3,3].tolist(),cameraWorldM=C.tolist(),K=K0.tolist(),size=[width,height],maskPixels=int(mask.sum())))
  print('local',len(views),int(mask.sum()),flush=True)
 assert len([v for v in views if v['group']=='owner'])==4 and len(views)>7
 with open(sp/'cameras.bin','wb') as f:
  f.write(struct.pack('<Q',len(views)))
  for i,v in enumerate(views,1):
   K=np.asarray(v['K']);w,h=v['size'];f.write(struct.pack('<iiQQdddd',i,1,w,h,K[0,0],K[1,1],K[0,2],K[1,2]))
 with open(sp/'images.bin','wb') as f:
  f.write(struct.pack('<Q',len(views)))
  for i,v in enumerate(views,1):f.write(struct.pack('<i7di',i,*v['quatWXYZ'],*v['translation'],i));f.write(v['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
 shutil.copyfile(a.warmstart,folder/'init.ply')
 m={'source':'Four owner-authorized private images and licensed filipb / Mapillary train views','worldOriginM':O.tolist(),'views':views,'limits':'Actual predeclared training photographs only. Local expected-depth support masks restrict optimization to established skyline, no sky/water. Private source images and camera details remain in Library.'};(a.out/'manifest.json').write_text(json.dumps(m,indent=2));print('joint views',len(views),flush=True)
if __name__=='__main__':main()
