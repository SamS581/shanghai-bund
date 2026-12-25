"""Whole-photo reserved vegetation and static masks from source labels,
registered to exact render camera. No training or fitting from holdout."""
import numpy as np,cv2,json,sys
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387/north-architecture-581-actual');cases=json.load(open(p/'cases-private.json'))['cases'];poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'}
args=sys.argv[1:];base=args[0] if args else 'candidate';cand=args[1] if len(args)>1 else 'canopy588';N=640;W=N;y,x=np.mgrid[:N,:N].astype('f4');rows=[];o=Image.new('RGB',(1140,3*400),'#151515');draw=ImageDraw.Draw(o)
for i,q in enumerate(cases):
 R=np.array(q['rotationWorldToCamera']);f=N/(2*np.tan(np.radians(q['fov'])/2));rays=np.stack(((x+.5-N/2)/f,(y+.5-N/2)/f,np.ones_like(x)),axis=-1)@R;local=rays@np.array(poses[q['sourceID']]['rotationCameraToWorld']);n=np.linalg.norm(local,axis=-1);lon=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);lat=.5-np.arcsin(local[...,1]/n)/np.pi
 L=np.array(Image.open(Path('capture/holdout')/(q['sourceID']+'-labels.png')));lab=cv2.remap(L,(lon*L.shape[1]-.5).astype('f4'),(lat*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 veg=cv2.erode((lab==8).astype('u1'),np.ones((5,5),'u1'))>0
 static=cv2.erode(np.isin(lab,[0,1,2,3,8,10]).astype('u1'),np.ones((5,5),'u1'))>0;notveg=static&~cv2.dilate((lab==8).astype('u1'),np.ones((5,5),'u1')).astype(bool)
 R0=np.array(Image.open(p/(q['key']+'-ref.jpg')).convert('RGB'))/255.;A=np.array(Image.open(p/base/(q['key']+'-oidn.png')).convert('RGB'))/255.;B=np.array(Image.open(p/cand/(q['key']+'-oidn.png')).convert('RGB'))/255.
 for name,mask in [('vegetation',veg),('static',static),('nonvegetationStatic',notveg)]:
  e0=float(np.abs(A[mask]-R0[mask]).mean());e1=float(np.abs(B[mask]-R0[mask]).mean());rows.append(dict(case=q['key'],region=name,pixels=int(mask.sum()),baselineRGBMAE=e0,candidateRGBMAE=e1,relativeReduction=(e0-e1)/e0,referenceMean=float(R0[mask].mean()),baselineMean=float(A[mask].mean()),candidateMean=float(B[mask].mean())))
 for j,(img,name) in enumerate([(R0,'actual whole-photo holdout'),(A,'previous actual'),(B,'candidate actual')]):
  im=Image.fromarray(np.uint8(img*255));im.thumbnail((380,380));o.paste(im,(j*380,i*400));draw.text((j*380+6,i*400+382),name,fill='white')
for j,folder in enumerate([base,cand]):
 im=Image.open(p/folder/'day-eye-175-oidn.png');im.thumbnail((380,380));o.paste(im,(j*380,800));draw.text((j*380+6,1182),folder+' actual eye-height day',fill='white')
o.save(p/(cand+'-actual-comparison-private.jpg'),quality=92);rep={'base':base,'candidate':cand,'results':rows,'limits':'Actual renderer and whole-photo labels, static/vegetation masks independently determined. Image appearance metrics include exposure/occlusion; actual shape and eye-height review required.'};(p/(cand+'-evaluation-public.json')).write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
