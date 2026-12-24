"""Compare strict versus relaxed/soft training-view water consensus on
the same wholly withheld static river rays. No heldout color enters projection.
"""
import argparse,json,io,functools,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from evaluate_layered_scene import direction_pixels
def main():
 p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('tile',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);a=p.parse_args();cv2.setNumThreads(2);a.out.mkdir(exist_ok=True,parents=True)
 m=json.load(open(a.manifest));train=sorted({v['photoId'] for v in m['views'] if v['role']=='train'});held=[v for v in m['views'] if v['role']=='holdout' and v['heading'] in [0,60,120,180] and v['pitch']==0];S=a.side;f=S/2/np.tan(np.radians(m['fovDegrees']/2));yy,xx=np.meshgrid((np.arange(S,dtype=np.float32)+.5-S/2)/f,(np.arange(S,dtype=np.float32)+.5-S/2)/f,indexing='ij');cam=np.stack([xx,yy,np.ones_like(xx)],-1);water=np.asarray(Image.open(a.tile).convert('RGB'),np.float32)/255
 results=[]
 with zipfile.ZipFile(a.capture) as z:
  poses={r['id']:r for r in json.load(z.open('poses.json'))['poses']};C0=np.array([poses[id]['cameraLocalM'] for id in train]);assert all(poses[id]['role']=='train' for id in train)
  @functools.lru_cache(maxsize=4)
  def load(id,role):
   assert poses[id]['role']==role;rgb=np.asarray(Image.open(a.originals/(id+'.jpg')).convert('RGB'));lab=np.asarray(Image.open(io.BytesIO(z.read(role+'/'+id+'-labels.png'))));dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),np.uint8));return rgb,lab,dyn
  for row in held:
   id=row['photoId'];assert poses[id]['role']=='holdout';q=np.array(row['quatWXYZ']);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();C=np.array(row['cameraWorldM']);ray=cam@R;dt=(-5.6-C[1])/np.where(ray[...,1]<-1e-6,ray[...,1],-1e-6);P=C+dt[...,None]*ray;horiz=np.linalg.norm(P[...,[0,2]]-C[[0,2]],axis=-1)
   waterRegion=(ray[...,0]>.35)&(ray[...,1]<-.017)&(horiz>38)&(horiz<450)
   rgb,lab,dyn=load(id,'holdout');Q=np.array(poses[id]['rotationCameraToWorld']);r=ray@Q;u,v=direction_pixels(r,rgb.shape[1],rgb.shape[0]);ref=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255
   lu,lv=direction_pixels(r,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn0=cv2.remap(dyn,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
   mask=waterRegion&np.isin(lbl,[0,1,9,255])&(dyn0==0)
   if mask.sum()<100:continue
   samples=[];strict=[];relaxed=[]
   for ci in np.argsort(np.linalg.norm(C0-C,axis=1))[:3]:
    q=poses[train[ci]];rgb,lab,dyn=load(train[ci],'train');delta=P-C0[ci];dist=np.linalg.norm(delta[...,::2],axis=-1);wn=delta/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1.e-6);r=wn@np.array(q['rotationCameraToWorld']);u,v=direction_pixels(r,rgb.shape[1],rgb.shape[0])
    sample=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255;lu,lv=direction_pixels(r,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(dyn,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
    ok=(dist>38)&(dist<610)&(wn[...,0]>.20)&(wn[...,1]<-.006)&(dy==0);relaxed.append(ok);strict.append(ok&~np.isin(lbl,[2,3,4,5,6,7,8,10]));samples.append(sample)
   A=np.stack(samples);rip=cv2.remap(water,((P[...,0]/6.5)%1*water.shape[1]-.5).astype(np.float32),((P[...,2]/6.5)%1*water.shape[0]-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   predictions={}
   for label,vv in [('strict',np.stack(strict)),('relaxed',np.stack(relaxed))]:
    weights=np.zeros_like(vv,dtype=np.float32)
    for i,j in [(0,1),(0,2),(1,2)]:
     agree=(vv[i]&vv[j])*np.clip((.13-np.max(abs(A[i]-A[j]),axis=-1))/.095,0,1);weights[i]+=agree;weights[j]+=agree
    den=weights.sum(0);col=np.sum(A*weights[...,None],axis=0)/np.maximum(den[...,None],1.e-6);blend=np.clip(den/.8,0,1)*np.clip((horiz-24)/41,0,1);predictions[label]=rip*(1-blend[...,None])+col*blend[...,None]
    if label=='relaxed':
     # Use an explicitly lower-confidence single view only as a soft fallback;
     # consensus remains authoritative when several observations agree.
     single=(A*vv[...,None]).sum(0)/np.maximum(vv.sum(0)[...,None],1);singleWeight=np.clip(vv.sum(0),0,1)*.35*(1-blend)
     predictions['soft']=predictions[label]*(1-singleWeight[...,None])+single*singleWeight[...,None]
   result={'photoId':id,'heading':row['heading'],'pixels':int(mask.sum()),**{k:float(np.abs(v-ref)[mask].mean()) for k,v in predictions.items()}};results.append(result);print(result,flush=True)
   for name,v in [('reference',ref),*predictions.items()]:
    out=np.zeros((S,S,4),np.uint8);out[mask,:3]=np.uint8(np.clip(v[mask],0,1)*255+.5);out[mask,3]=255;Image.fromarray(out).save(a.out/f'{id}-{row["heading"]}-{name}.png')
 weights=[r['pixels'] for r in results];report={'views':results,'weightedMAE':{k:float(np.average([r[k] for r in results],weights=weights)) for k in ['strict','relaxed','soft']},'eligiblePixels':sum(weights),'limits':'Only approximate physical river rays 38–450m east, heldout semantic static eligibility. Does not measure reflections dynamics or full surface.'};(a.out/'metrics.json').write_text(json.dumps(report,indent=2));print(report['weightedMAE'])
if __name__=='__main__':main()
