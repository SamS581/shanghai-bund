"""Eight entire 2026 appearance-reserve ring images, no colors used to
fit tower. Compare source-observed approximate antenna tip and upper/lower
sphere silhouette boxes to fixed published physical diameter/height
projection from prior axis vs new constrained axis. No model refit."""
import numpy as np,json,math
from pathlib import Path
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-tower-physical-1536';T=json.load(open(D/'pearl-tower-1536-public.json'));Q=json.load(open(D/'tower-whole-photo-reserves-1536-private.json'));F=json.load(open(P/'pearl-ring-tower-calibration-1529/fixed-height-axis-1534-public.json'))
# Manually read visible source silhouette edges on predeclared crop.
# Each row tip (x,y), upper[xmin,ymin,xmax,ymax], lower[...].
OBS=[
([128,111],[87,154,169,197],[84,309,175,376]),
([131,100],[87,138,178,180],[80,290,185,363]),
([133,109],[88,151,175,195],[87,301,180,375]),
([129,126],[94,177,164,212],[89,335,169,390]),
([131,150],[104,209,158,245],[99,358,162,406]),
([127,160],[102,225,155,254],[101,366,158,409]),
([130,157],[102,219,158,250],[98,363,161,407]),
([129,133],[96,185,162,224],[92,340,166,397])]
A=np.array(T['axisXZ']);old=np.array([883.4889083593732,-251.6992518569958]);base=T['baseYAssumed'];bias=F['commonImageVerticalBiasPx']
def project(v,q):
 C=np.array(q['C']);R=np.array(q['R']);u=(np.array(v)-C)@R;dep=np.linalg.norm(u,axis=-1);x=np.mod(np.arctan2(u[...,0],-u[...,2]),2*np.pi)*q['W']/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(u[...,1]/dep,-1,1))/np.pi)*q['H']-.5+bias;x=(x-q['x0']+q['W']/2)%q['W']-q['W']/2
 return np.stack([x,y],-1)
def outline(axis,height,r,q):
 center=np.array([axis[0],base+height,axis[1]]);C=np.array(q['C']);v=center-C;d=np.linalg.norm(v);u=v/d;t=C+u*(d-r*r/d);radius=r*np.sqrt(1-r*r/(d*d));v0=np.cross(u,[0,1,0]);v0/=np.linalg.norm(v0);w=np.cross(u,v0);a=np.linspace(0,2*np.pi,360);v=t+radius*(np.cos(a)[:,None]*v0+np.sin(a)[:,None]*w);uv=project(v,q);return uv,np.r_[uv.min(0),uv.max(0)]
I=Image.open('/tmp/tower-heldout-crops-1536.jpg').convert('RGB');d=ImageDraw.Draw(I);meta=[]
for i,q in enumerate(Q):
 oo=OBS[i];row={'reserveIndex':i}
 for axis,key,color in [(old,'oldAxis','#ff5e42'),(A,'newAxis','#27ff7f')]:
  tip=project([[axis[0],base+468,axis[1]]],q)[0];x0=(i%4)*260;y0=(i//4)*520+20;tipErr=float(np.linalg.norm(tip-oo[0]));errs=[];ious=[]
  for j,(hh,rr) in enumerate([(272.5,22.5),(93.,25.)]):
   points,pred=outline(axis,hh,rr,q);o=np.asarray(oo[j+1]);c0=(pred[:2]+pred[2:])/2;c1=(o[:2]+o[2:])/2;errs.append(float(np.linalg.norm(c0-c1)));inter=np.maximum(0,np.minimum(pred[2:],o[2:])-np.maximum(pred[:2],o[:2])).prod();a0=(pred[2:]-pred[:2]).prod();a1=(o[2:]-o[:2]).prod();ious.append(float(inter/(a0+a1-inter)));d.line([(x0+x,y0+y)for x,y in points],fill=color,width=2)
  x,y=tip;d.line((x0+x-6,y0+y,x0+x+6,y0+y),fill=color,width=2);d.line((x0+x,y0+y-6,x0+x,y0+y+6),fill=color,width=2);row[key]={'tipPx':tipErr,'sphereCenterPx':errs,'sphereBoxIoU':ious}
 meta.append(row)
def metrics(key):
 p=[v for q in meta for v in [q[key]['tipPx']]+q[key]['sphereCenterPx']];iou=[v for q in meta for v in q[key]['sphereBoxIoU']];return {'all24LandmarkMedianPx':float(np.median(p)),'all24LandmarkMeanPx':float(np.mean(p)),'sphereMeanBoxIoU':float(np.mean(iou))}
rep={'whollyReservedAppearanceViews':len(meta),'shapeSourceResolution':[1920,960],'knownPhysicalHeightAndDiameterUsed':True,'commonSourceBiasFixedFromPriorTraining':bias,'ablationOldAxis':metrics('oldAxis'),'newConstrainedAxis':metrics('newAxis'),'views':meta,'limits':'Manual approximate bbox/antenna picks on held-out inputs, no model tuning. Bbox IoU checks geometry not photorealistic color or exact silhouette. Old axis with same physical dimensions, not full old mesh comparison.'}
(D/'heldout-tower-shape-1538-public.json').write_text(json.dumps(rep,indent=2));(D/'heldout-tower-picks-1538-private.json').write_text(json.dumps(OBS));I.save(D/'heldout-tower-proof-1538-private.jpg',quality=93);print(rep,flush=True)
