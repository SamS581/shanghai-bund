"""Freeze exact heldout crops and face coverage masks before rendering.
Training selection is based solely on corroboration and visual quality.
"""
from pathlib import Path
import json,math,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt
p=Path('quality-pilot-387');out=p/'pier-plane-audit-1309/actual-ref-1311';out.mkdir(parents=True,exist_ok=True)
f=json.load(open(p/'pier-surface-faces-543-private.json'));poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];A={q['index']:q for q in json.load(open(p/'pier-plane-audit-1309/offsets-1309-private.json'))['rows'] if q['accepted']};sel=sorted(A);cases=[]
# Selected training-only front faces with original native stone appearance.
for idx in sel:
 a=f[idx];V=np.array(a['world']);N=np.array(a['normal']);c=V.mean(0)
 cand=[]
 for q in poses:
  d=np.array(q['cameraLocalM'])-c;dist=np.linalg.norm(d);cos=N@d/dist
  if cos>.35 and dist<18:cand.append((cos/dist**2,q))
 if not cand:continue
 q=max(cand,key=lambda x:x[0])[1];C=np.array(q['cameraLocalM']);center=(c-C);center/=np.linalg.norm(center);right=np.cross(center,[0.,1.,0.]);right/=np.linalg.norm(right);down=np.cross(center,right);R=np.stack([right,down,center])
 W=512;focal=W/2/math.tan(math.radians(48)/2);U,T=np.meshgrid(np.arange(W)+.5-W/2,np.arange(W)+.5-W/2);ray=np.stack([U/focal,T/focal,np.ones_like(U)],-1)@R@np.array(q['rotationCameraToWorld'])
 norm=np.linalg.norm(ray,axis=-1);I=np.array(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'))
 def remap(im):
  hh,ww=im.shape[:2];u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*ww/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*hh-.5
  return im[np.clip(np.rint(v).astype(int),0,hh-1),np.rint(u).astype(int)%ww]
 rgb=remap(I);Image.fromarray(rgb).save(out/f'{idx}-reference.png')
 L=np.array(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));labels=remap(L)
 P=(V-C)@R.T;uv=np.stack([P[:,0]*focal/P[:,2]+W/2,P[:,1]*focal/P[:,2]+W/2],-1);PV=(V+N*A[idx]['offsetM']-C)@R.T;uv2=np.stack([PV[:,0]*focal/PV[:,2]+W/2,PV[:,1]*focal/PV[:,2]+W/2],-1)
 mask=Image.new('L',(W,W));ImageDraw.Draw(mask).polygon([tuple(x) for x in uv.tolist()],fill=255);ImageDraw.Draw(mask).polygon([tuple(x) for x in uv2.tolist()],fill=255);m=(np.array(mask)>0)&np.isin(labels,[1,2,3,4]);m=binary_erosion(m,iterations=2);Image.fromarray(np.uint8(m)*255).save(out/f'{idx}-mask.png')
 cases.append(dict(index=idx,C=C.tolist(),RworldToCamera=R.tolist(),focalPx=focal,size=W,reference=f'{idx}-reference.png',mask=f'{idx}-mask.png',maskPixels=int(m.sum()),sourceId=q['id'],predictedOffsetM=A[idx]['offsetM']))
(out/'cases-private.json').write_text(json.dumps(cases,indent=2));print('heldout test cases',len(cases),'fixed static mask pixels', [q['maskPixels'] for q in cases])
