"""Recolor existing longitudinal 3D geometry from actual aligned public
training-only day/night observations, with explicit inferred fallback where
cross-time source support is missing. No holdout data is read."""
import argparse,json,numpy as np,cv2,struct
from PIL import Image
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
O=np.array(json.load(open('longitudinal-native-252/manifest.json'))['worldOriginM']);f=np.load(a.model);keys=['means','scales','quats','opacities','sh'];D={k:f[k].copy() for k in keys};P=D['means']+O;dc=np.clip(.5+D['sh'][:,0]*.2820947918,0,1);n=len(P);old=np.load('longitudinal-native-252/old-far.npz')['means']+O
G=json.load(open('bund-progress/data/reconstruction/photoreal-daylight-and-rigid-georef.json'))['rigidAlignment']['results'];report={}
# Existing shared far geometry alongside new longitudinal geometry constrains
# only obvious foreground occlusion. Never assume a raw source image is exact.
for mode,root in [('day',Path('daytime-prepared/day')),('night',Path('nighttime-prepared/night'))]:
 mm=json.load(open(root/'manifest.json'));g=G[mode];W=np.array(g['worldFromRelativeModel']);pivot=np.array(g['pivotWorldM']);s=mm['size'];w,h=s
 with open(root/'train/sparse/0/cameras.bin','rb') as fp:_,_,_,_,_,fx,fy,cx,cy=struct.unpack('<QiiQQ4d',fp.read(64))
 colors=np.zeros((n,3),np.float32);sq=colors.copy();count=np.zeros(n,np.int16);visible=count.copy();pcache=[]
 for q in mm['views']:
  if q['role']!='train':continue
  R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()@W.T;C=pivot+W@(np.array(q['cameraWorldM'])-pivot);pc=(P-C)@R.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*fx+cx).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*fy+cy).astype(int);ix=np.flatnonzero((z>80)&(u>=3)&(u<w-3)&(v>=3)&(v<h-3));uu=u[ix];vv=v[ix]
  if len(ix)==0:continue
  visible[ix]+=1
  # nearest projected measured geometry approximate occlusion (tolerate stereo error)
  t=(old-C)@R.T;tZ=t[:,2];tu=np.rint(t[:,0]/np.maximum(tZ,.1)*fx+cx).astype(int);tv=np.rint(t[:,1]/np.maximum(tZ,.1)*fy+cy).astype(int);valid=(tZ>50)&(tu>=0)&(tu<w)&(tv>=0)&(tv<h)
  zb=np.full((h,w),1e6,np.float32);np.minimum.at(zb,(tv[valid],tu[valid]),tZ[valid]);np.minimum.at(zb,(vv,uu),z[ix]);zb=cv2.erode(zb,np.ones((7,7),np.uint8));occluded=zb[vv,uu]<z[ix]*.78
  img=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'),np.float32)/255;mask=np.asarray(Image.open(root/'train/masks'/(q['photoId']+'.png')).convert('L'))>128;mask=cv2.erode(np.uint8(mask),np.ones((5,5),np.uint8))>0
  im=cv2.blur(img,(5,5));rgb=im[vv,uu];light=rgb.mean(-1);sat=rgb.max(-1)-rgb.min(-1);green=rgb[:,1]>np.maximum(rgb[:,0],rgb[:,2])+.08
  # Overcast sky is highly luminous and low saturation; at night reject
  # near-black pixels where both source and existing dusk are brighter.
  if mode=='day':sky=(light>.69)&(sat<.14);plausible=~sky&~green&(light>.10)&(light<.87)
  else:plausible=(light>.035)&~green&((light>.075)|(dc[ix].mean(-1)<.30))
  ok=mask[vv,uu]&~occluded&plausible;ii=ix[ok];colors[ii]+=rgb[ok];sq[ii]+=rgb[ok]**2;count[ii]+=1
  pcache.append({'photoId':q['photoId'],'eligiblePoints':int(ok.sum())})
 avg=colors/np.maximum(count,1)[:,None];std=np.sqrt(np.maximum(sq/np.maximum(count,1)[:,None]-avg*avg,0).mean(-1));strong=(count>=3)&(std<(.095 if mode=='day' else .13));strong&=(count/np.maximum(visible,1)>.50)
 # Fit a bounded linear color transform exclusively from mutually agreeing
 # observed static material; use a fixed, disclosed fallback if too sparse.
 if strong.sum()>200:
  src=dc[strong];target=avg[strong];rng=np.random.default_rng(255);sel=rng.choice(len(src),min(40000,len(src)),replace=False);src=src[sel];target=target[sel];X=np.column_stack([src,np.ones(len(src))]);A=np.linalg.lstsq(X,target,rcond=None)[0];pred=X@A;err=np.abs(pred-target).mean(-1);ok=err<np.quantile(err,.75);A=np.linalg.lstsq(np.vstack([X[ok],np.eye(4)*4]),np.vstack([target[ok],np.vstack([np.eye(3),np.zeros((1,3))])*4]),rcond=None)[0]
  if np.max(np.abs(A))>2 or np.max(np.abs(A[-1]))>.35:A=None
 else:A=None
 if A is None:
  if mode=='day':fallback=dc*.86+.075;fallback=fallback*.85+fallback.mean(-1,keepdims=True)*.15
  else:
   y=dc.mean(-1,keepdims=True);fallback=dc*(.50+.30*np.clip((y-.55)/.45,0,1))
 else:fallback=np.clip(np.column_stack([dc,np.ones(n)])@A,0,1)
 blend=np.zeros(n,np.float32);blend[strong]=np.clip((count[strong]-2)*.18,.25,.80);target=np.clip(avg*blend[:,None]+fallback*(1-blend[:,None]),0,1);new={k:v.copy() for k,v in D.items()};new['sh'][:,0]=(target-.5)/.2820947918;new['sh'][:,1:]*=.35 if mode=='day' else .55
 path=a.out/(mode+'.npz');np.savez_compressed(path,**new,step=f['step']);export_ply(path,a.out/('shared-longitudinal-'+mode+'.ply'))
 report[mode]={'points':n,'observedConsensusPoints':int(strong.sum()),'coverageFraction':float(strong.mean()),'sourceTrainingViews':len(pcache),'fitMatrix':None if A is None else A.tolist(),'perPhoto':pcache,'limits':'Explicitly inferred colors where no three-view public training color agreement; no authentic full-route day/night survey. Geometry unchanged.'}
 print(mode,{k:v for k,v in report[mode].items() if k!='perPhoto'},flush=True)
json.dump(report,open(a.out/'report.json','w'),indent=2)
