import numpy as np,json
from pathlib import Path
O=Path(__file__).parent;P=O.parent
r=json.load(open(O/'grade-tracks-private.json'))['fits'];pts=np.array([v['xyz']for v in r.values()])
pit=np.array(json.load(open(P/'signal-lower-planter-candidate/tree-pit-fit-private.json'))['paramsXYZRadius'])[:3]
cent=pts.mean(0);A=np.c_[pts[:,0]-cent[0],pts[:,2]-cent[2],np.ones(len(pts))];coef=np.linalg.lstsq(A,pts[:,1],rcond=None)[0];print('band plane',cent,coef,'resid',A@coef-pts[:,1],'pitPred',np.dot([pit[0]-cent[0],pit[2]-cent[2],1],coef))
b=np.array(json.load(open(P/'signal-lower-landscape-1602/lower-fixture-measurements-public.json'))['features']['bin_base_left']['xyz']);print('binbase delta',b,np.dot([b[0]-cent[0],b[2]-cent[2],1],coef)-b[1])
for f in [P/'signal-lower-stereo-1600/lower-stereo-private.npz',P/'west-full-static-stereo-1586/west-stereo-1586-private.npz']:
 d=np.load(f);q=d['xyz'];lab=d['label'];ref=d['reference'];ok=np.all(np.isfinite(q),axis=1)&(q[:,0]>184)&(q[:,0]<204)&(q[:,2]>541)&(q[:,2]<554)&(lab==0)&(q[:,1]<-4.5)&(q[:,1]>-8)
 print(f.name,len(q),ok.sum())
 for x0 in range(184,204,2):
  for z0 in range(542,554,2):
   k=ok&(q[:,0]>=x0)&(q[:,0]<x0+2)&(q[:,2]>=z0)&(q[:,2]<z0+2)
   if k.sum()>5: print(x0,z0,k.sum(),len(np.unique(ref[k])),np.quantile(q[k,1],[.1,.5,.9]).round(3).tolist())
