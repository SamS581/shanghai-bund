"""Training-only alignment of the old inferred hedge row to directly
observed dark-green source masks. Bounded local landward shift and unchanged
root height; actual render validation required."""
import numpy as np,cv2,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=np.load(R/'northern-existing-hedge-samples-private.npz')['points'];G=np.load(R/'northern-lawn-landward-support-private.npz');F,N,base=G['F'],G['N'],G['base'];Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];rows=Q['training'];masks=[]
for i in rows:
 im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1].astype(np.float32)/255;r,g,b=im.transpose(2,0,1);l=im@np.array([.2126,.7152,.0722]);h,w=l.shape;y,x=np.indices(l.shape);m=(y>=h*.425)&(y<=h*.535)&(g>r*.90)&(g>b*1.16)&(l<.18)&(l>.009)&(g-b>.018);m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8));masks.append(m)
trials=[]
for off in np.arange(-.9,.41,.15):
 q=P.copy();q[:,[0,2]]+=off*N;per=[]
 for i,m in zip(rows,masks):
  d=(q-C[i])@A.T;uv=np.rint(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2]).astype(int);x,y=uv.T;ok=(d[:,2]>1)&(x>=0)&(x<m.shape[1])&(y>=0)&(y<m.shape[0]);frac=float(m[y[ok],x[ok]].mean())if ok.sum()>100 else None
  if frac is not None:per.append(frac)
 if len(per)>=3:trials.append({'crossShiftM':float(off),'viewCount':len(per),'medianDarkGreenSupport':float(np.median(per)),'perView':per})
trials.sort(key=lambda d:-d['medianDarkGreenSupport']);print(trials[:5])
(R/'northern-existing-hedge-shift-public.json').write_text(json.dumps({'limits':'Training-only dark-green projected sample support of existing inferred hedge; no visibility correction or root audit, no heldout selection.','trials':trials},indent=2))
