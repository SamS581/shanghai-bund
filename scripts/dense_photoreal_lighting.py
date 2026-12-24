"""Calibrated perspective MVS for independent day/night training views.
Plane sweep across nearby static masked training images, then cross-reference
metric depth agreement. No entire-photo holdout RGB or provider points used.
"""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from augment_photoreal_seeds import write_cloud
def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--width',type=int,default=512);p.add_argument('--workers',type=int,default=3);p.add_argument('--max-refs',type=int,default=24);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
 m=json.load(open(a.root/'manifest.json'));rows=[v for v in m['views'] if v['role']=='train'];assert not {r['photoId'] for r in rows}&{r['photoId'] for r in m['views'] if r['role']=='holdout'}
 W=a.width;H=int(W*m['size'][1]/m['size'][0]);c=np.loadtxt(a.root/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0];f=float(c[4])*W/int(c[2]);K=np.array([[f,0,W/2-.5],[0,f,H/2-.5],[0,0,1]],np.float32);invK=np.linalg.inv(K);C=np.array([q['cameraWorldM'] for q in rows],np.float32);R=np.array([Rotation.from_quat(np.asarray(q['quatWXYZ'])[[1,2,3,0]]).as_matrix() for q in rows],np.float32)
 imgs=[];masks=[];gray=[];features=[]
 for q in rows:
  path=a.root/'train/images'/q['name'];rgb=np.asarray(Image.open(path).convert('RGB').resize((W,H),Image.Resampling.BOX));mask=np.asarray(Image.open(a.root/'train/masks'/(path.stem+'.png')).convert('L').resize((W,H),Image.Resampling.NEAREST))>128
  # Exposure normalization per local region, plus gradient strength. This is
  # used only for matching, actual source RGB retained as point color.
  g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255;mean=cv2.boxFilter(g,-1,(13,13));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(13,13))-mean*mean,0)+.002);norm=np.clip((g-mean)/std,-3,3);grad=np.sqrt(cv2.Sobel(g,-1,1,0,ksize=3)**2+cv2.Sobel(g,-1,0,1,ksize=3)**2);imgs.append(rgb);masks.append(mask);gray.append(g);features.append((norm,grad))
 refids=np.linspace(0,len(rows)-1,min(len(rows),a.max_refs),dtype=int);diff=np.linalg.norm(C[:,None]-C[None],axis=-1);angle=np.degrees(np.arccos(np.clip(R[:,2]@R[:,2].T,-1,1)));depths=np.geomspace(.65,160,64).astype(np.float32)
 def choose(i,allowed):
  k=np.array([j for j in allowed if j!=i and .50<diff[i,j]<16 and angle[i,j]<45]); 
  if len(k)<2:k=np.array([j for j in allowed if j!=i and .22<diff[i,j]<22 and angle[i,j]<60])
  return k[np.argsort(np.abs(np.log(np.maximum(diff[i,k],.1)/2.5))+.018*angle[i,k])[:4]]
 def sweep(i):
  js=choose(i,range(len(rows)));assert len(js)>=2,(i,js);ref,refgrad=features[i];mask=masks[i];maps=[]
  for j in js:
   rel=R[j]@R[i].T;t=R[j]@(C[i]-C[j]);maps.append((j,K@rel@invK,np.outer(K@t,invK[2])))
  costs=[]
  for d in depths:
   pair=[]
   for j,A,B in maps:
    mat=A+B/d;im=cv2.warpPerspective(features[j][0],mat,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0);g=cv2.warpPerspective(features[j][1],mat,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0);ok=cv2.warpPerspective(np.uint8(masks[j]),mat,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT)>0
    cost=np.minimum(abs(im-ref),2)*.35+np.minimum(abs(g-refgrad),1)*.20;count=cv2.boxFilter(ok.astype(np.float32),-1,(5,5));value=cv2.boxFilter(cost*ok,-1,(5,5))/np.maximum(count,.001);pair.append(np.where(count>.85,value,1e3))
   stack=np.sort(np.stack(pair),axis=0);score=(stack[0]+stack[1])*.5;costs.append(score.astype(np.float32))
  cost=np.stack(costs);k=np.argmin(cost,axis=0);best=np.take_along_axis(cost,k[None],axis=0)[0];# alternative separated by >=3 planes
  idx=np.arange(len(depths))[:,None,None];alt=np.min(np.where(abs(idx-k[None])>=3,cost,1e3),axis=0)
  gain=alt-best;tex=cv2.boxFilter(refgrad,-1,(5,5));valid=mask&(best<.16)&(gain>.015)&(tex>.045)&(k>0)&(k<len(depths)-1)
  d=depths[k];# inverse-depth neighboring parabola refinement
  km=np.maximum(k-1,0);kp=np.minimum(k+1,len(depths)-1);low=np.take_along_axis(cost,km[None],0)[0];high=np.take_along_axis(cost,kp[None],0)[0];shift=np.clip(.5*(low-high)/np.maximum(low+high-2*best,1e-5),-.5,.5);d=d*np.exp(shift*np.log(depths[1]/depths[0]));np.savez_compressed(a.out/(rows[i]['photoId']+'-raw.npz'),depth=d,valid=valid,cost=best);print('raw',rows[i]['photoId'],int(valid.sum()),flush=True);return i
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(sweep,refids))
 raw={i:np.load(a.out/(rows[i]['photoId']+'-raw.npz')) for i in refids};yy,xx=np.meshgrid(np.arange(H,dtype=np.float32),np.arange(W,dtype=np.float32),indexing='ij');rays=np.stack([(xx-K[0,2])/f,(yy-K[1,2])/f,np.ones_like(xx)],-1);points=[];rgb=[];counts=[]
 for i in refids:
  cur=raw[i];d=cur['depth'];P=C[i]+(rays*d[...,None])@R[i];votes=np.zeros((H,W),np.uint8)
  for j in choose(i,refids):
   V=(P-C[j])@R[j].T;zz=V[...,2];u=(V[...,0]/np.maximum(zz,.001)*f+K[0,2]).astype(np.float32);v=(V[...,1]/np.maximum(zz,.001)*f+K[1,2]).astype(np.float32);q=raw[j];other=cv2.remap(q['depth'],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);ok=cv2.remap(np.uint8(q['valid']),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;agree=ok&(zz>.3)&(abs(other-zz)<np.maximum(.22,.065*zz));votes+=agree
  good=cur['valid']&(votes>=1);strong=good&(votes>=2);assert np.isfinite(P[good]).all()
  if good.any():points.append(P[good]);rgb.append(imgs[i][good])
  np.savez_compressed(a.out/(rows[i]['photoId']+'-depth.npz'),depth=d,valid=good,agreement=votes)
  counts.append({'photoId':rows[i]['photoId'],'rawPixels':int(cur['valid'].sum()),'supportedPixels':int(good.sum()),'multipleReferenceSupport':int(strong.sum())});print('validated',counts[-1],flush=True)
 if not points:
  out={'views':counts,'status':'No reliable stereo','limits':'Training only'};(a.out/'report.json').write_text(json.dumps(out,indent=2));return
 P=np.concatenate(points);RGB=np.concatenate(rgb);center=np.array(m['worldOriginM']);camNN=cKDTree(C).query(P,workers=4)[0];voxel=np.select([camNN<8,camNN<25],[.035,.075],default=.20);key=np.column_stack([np.floor(P/voxel[:,None]).astype(np.int32),(voxel*1000).astype(np.int32)]);_,ii=np.unique(key,axis=0,return_index=True);P=P[ii];RGB=RGB[ii]
 # Remove isolated points. Preserve measured colors and label coverage as partial.
 d,_=cKDTree(P).query(P,k=min(4,len(P)),workers=4);k=d[:,-1]<np.maximum(.20,.04*cKDTree(C).query(P,workers=4)[0]);P=P[k];RGB=RGB[k];write_cloud(a.out/'sparse/0',(P-center).astype(np.float32),RGB);np.savez_compressed(a.out/'measured-seeds.npz',xyz=(P-center).astype(np.float32),rgb=RGB)
 out={'source':m['source'],'lighting':m['lighting'],'width':W,'height':H,'references':len(refids),'trainViews':len(rows),'supportedSamples':sum(r['supportedPixels'] for r in counts),'multiReferenceSamples':sum(r['multipleReferenceSupport'] for r in counts),'fusedSeeds':len(P),'views':counts,'limits':'Perspective depth plane sweep, 64 logarithmic metric planes; dynamic masks and agreement at >=1 independent reference, sparse close detail and sky excluded by confidence. Relative pose accuracy limits depth; no whole-photo holdout used.'};(a.out/'report.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='views'},flush=True)
if __name__=='__main__':main()
