"""Warm start real daytime skyline with measured independent wide-baseline seeds.
Keep existing selected old field, add only supported nonduplicate surface
samples. Private source photographs are never included in repository.
"""
import argparse,json,struct,shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image
from photoreal_ply import export_ply
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('extra',type=Path);p.add_argument('depth',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
m=json.load(open(a.base/'manifest.json'));O=np.array(m['worldOriginM']);f=np.load(a.base/'old-day.npz');keys=['means','scales','quats','opacities','sh'];old={k:f[k].copy() for k in keys};d=np.load(a.depth/'measured-private-day-points.npz');P=d['xyz']-O;rgb=d['rgb'];support=d['otherDepthMaps'];dist=cKDTree(old['means']).query(P,workers=4)[0]
g=(support>=2)&(dist>1.5)&(dist<45)&(rgb.mean(1)>35);P=P[g];rgb=rgb[g];support=support[g];dist=dist[g];assert len(P)>2000,len(P)
# 1m voxels, select reliable evidence and favor near real geometry.
order=np.lexsort((dist,-support.astype(int)));P=P[order];rgb=rgb[order];support=support[order];key=np.floor(P/1.1).astype(int);_,unique=np.unique(key,axis=0,return_index=True);P=P[unique];rgb=rgb[unique];support=support[unique]
n=len(P);nn=cKDTree(P).query(P,k=min(4,n),workers=4)[0];scale=np.clip(np.median(nn[:,1:],axis=1)*.6, .75,6);dcol=(rgb/255.-.5)/.28209479177387814;sh=np.zeros((n,9,3),np.float32);sh[:,0]=dcol
quats=np.zeros((n,4),np.float32);quats[:,0]=1
new={'means':P.astype('f4'),'scales':np.repeat(np.log(scale)[:,None],3,axis=1).astype('f4'),'quats':quats,'opacities':np.full(n,-1.7,'f4'),'sh':sh}
init={k:np.concatenate([old[k],new[k]]) for k in keys};np.savez_compressed(a.out/'initial.npz',**init,step=np.array(0));np.savez_compressed(a.out/'new-seeds.npz',**new,step=np.array(0))
for d in ['train/images','train/masks','train/sparse/0']:(a.out/d).mkdir(exist_ok=True,parents=True)
rows=[]
for root in [a.base,a.extra]:
 j=json.load(open(root/'manifest.json'))
 for q in j['views']:
  if q['role']!='train':continue
  r=q.copy();name=q['name'];stem=Path(name).stem;src=root/'train/images'/name;mask=root/'train/masks'/(stem+'.png')
  if not mask.exists():mask=root/'train/masks'/(name+'.png')
  assert src.exists() and mask.exists(),(src,mask)
  dst=a.out/'train/images'/name;dm=a.out/'train/masks'/(stem+'.png');shutil.copy2(src,dst);shutil.copy2(mask,dm)
  Q=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.asarray(q['cameraWorldM']);r['translation']=(-Q@(C-O)).tolist()
  K=np.array(q['K']);w,h=Image.open(src).size;r['size']=[w,h];r['K']=K.tolist();r['name']=name;rows.append(r)
assert len({q['name'] for q in rows})==len(rows)
base=a.out/'train/sparse/0'
with open(base/'cameras.bin','wb') as f:
 f.write(struct.pack('<Q',len(rows)))
 for i,q in enumerate(rows):
  K=np.asarray(q['K']);w,h=q['size'];f.write(struct.pack('<iiQQ4d',i+1,1,w,h,K[0,0],K[1,1],K[0,2],K[1,2]))
with open(base/'images.bin','wb') as f:
 f.write(struct.pack('<Q',len(rows)))
 for i,q in enumerate(rows):
  f.write(struct.pack('<i7di',i+1,*q['quatWXYZ'],*q['translation'],i+1));f.write(q['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
export_ply(a.out/'initial.npz',a.out/'train/init.ply')
m2={'worldOriginM':O.tolist(),'views':rows,'trainImages':len(rows),'oldCount':len(old['means']),'newCount':n,'initialCount':len(init['means']),'source':'Actual train-only public 2025 and owner-authorized frames; additional seeds supported by two independent stereo depth maps. Owner raw images stay private.'};(a.out/'manifest.json').write_text(json.dumps(m2,indent=2));print({k:v for k,v in m2.items() if k!='views'})
