"""Use validated principal-point crop corrections, keep original calibrated
world camera pose/focal values. Source images are the project's existing mode
training photos, not final independent references."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
O=Path('journey-expansion-1493/signal-east-multiview-1958')
p=json.load(open(O/'east-day2-manual-recalibration-public.json'));P={q['landmark']:np.array(q['triangulatedWorld'])for q in p['controls']};names=['Pearl upper sphere center','Shanghai Tower roof center','SWFC top-right corner'];X=np.array([P[n]for n in names])
coords={'owner-night-00':[[350,253],[470,236],[438,269]],'owner-night-02':[[199,244],[328,224],[298,258]],'owner-night-04':[[286,260],[504,236],[473,280]],'owner-night-05':[[313,231],[523,202],[480,260]],'owner-night-06':[[254,263],[556,210],[509,271]]}
out={};rep=[]
for mode,rows in json.load(open(O/'east-mode-source-calibration-private.json')).items():
 for q in rows:
  name=q['group'].split()[-1];w,h=q['imageDimensions'];A=np.array(q['axesBlender'])[:,[0,2,1]];A[:,2]*=-1;C=np.array(q['originBlender'])[[0,2,1]];C[2]*=-1;fx,fy=np.array(q['focalNormalized'])*[w,h];shift=np.zeros(2)
  if name=='day-2-color':
   shift=np.array(json.load(open(O/'east-day2-principal-shift-public.json'))['principalShiftNativePixels'])
  if mode=='night':
   scale=min(800/w,650/h);v=(X-C)@A.T;xy=v[:,:2]/v[:,2,None]*[fx,fy]+[w/2,h/2];act=np.array(coords[name])/scale
   candidate=np.median(act[:2]-xy[:2],axis=0);before=np.linalg.norm(xy[2]-act[2]);after=np.linalg.norm(xy[2]+candidate-act[2]);ifaccept=after<before
   if ifaccept:shift=candidate
   rep.append({'source':name,'fitControlCount':2,'heldOutControlCount':1,'beforeHeldOutNativePx':float(before),'candidateHeldOutNativePx':float(after),'correctionApplied':bool(ifaccept),'principalShiftNativePixels':shift.tolist()})
  K=np.array([[fx,0,w/2+shift[0]],[0,fy,h/2+shift[1]],[0,0,1.]])
  out[name]={'mode':mode,'color':q['sourceColor'],'depth':q['sourceDepth'],'originMap':C.tolist(),'frameMap':A.tolist(),'K':K.tolist(),'dimensions':[w,h]}
(O/'east-mode-corrected-cameras-private.json').write_text(json.dumps(out,indent=2));(O/'east-mode-principal-correction-public.json').write_text(json.dumps({'night':rep,'limits':'Manual crop-center shifts checked against one separate architecture landmark per night photo, physical camera pose/focal prior preserved. Source photos are training data; actual scene outcome pending.'},indent=2))
# Actual corrected day2 source outline from chosen geometry.
gold=json.load(open(O/'east-gold-cylinder-fit-public.json'));x,z=gold['worldCenterXZ'];r=gold['radiusMeters'];lo,hi=gold['estimatedVisibleFacadeHeightRange'];t=np.linspace(0,2*np.pi,180);G=np.concatenate([np.c_[x+r*np.cos(t),np.full(len(t),h),z+r*np.sin(t)]for h in [lo,hi]]);P=np.load(O/'east-selected-green-high53-private.npz')['position']
for name in ['day-2-color','commons165','owner-night-00','owner-night-04','owner-night-06']:
 a=out[name];im=cv2.imread(str(O/f"mode-{a['mode']}-sources-private"/a['color']),cv2.IMREAD_UNCHANGED);C=np.array(a['originMap']);A=np.array(a['frameMap']);K=np.array(a['K'])
 for label,X in [('gold',G),('green-high',P)]:
  v=(X-C)@A.T;p=v[:,:2]/v[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];hull=cv2.convexHull(np.rint(p).astype(np.int32));cv2.polylines(im,[hull],True,(255,255,0,255)if label=='gold' else(0,255,0,255),max(2,im.shape[1]//500))
 im=Image.fromarray(cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2RGB));im.thumbnail((880,550));im.save(O/f'mode-{name}-corrected-overlay-private.jpg',quality=89)
print(rep)
