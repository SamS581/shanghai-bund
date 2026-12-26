"""Recover actual local paving joint directions, pitch and phase from
cross-station supported DAY native atlas. Fit dark narrow line structure,
spatial reserve cells withheld, compare earlier rejected tile-08 fit.
No appearance reserve photos or fabricated joints; geometry candidate only."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349/native-ground-atlas-1362';o=d/'joint-fit-1372';o.mkdir(exist_ok=True);A=np.asarray(Image.open(d/'day-native-ground-atlas-1362-private.png').convert('RGBA'),'f4')/255;q=json.load(open(d/'atlas-1362-public.json'));x0,z0,x1,z1=q['boundsXZ'];step=q['gridM'];H,W=A.shape[:2];X,Z=np.meshgrid(x0+(np.arange(W)+.5)*step,z0+(np.arange(H)+.5)*step);m=A[...,3]>.38;y=A[...,:3]@np.array([.2126,.7152,.0722]);# normalized local smoothing, exclude unsupported mask edge
smooth=gaussian_filter(y*m,2.1)/np.maximum(gaussian_filter(m.astype('f4'),2.1),1e-4);broad=gaussian_filter(y*m,11)/np.maximum(gaussian_filter(m.astype('f4'),11),1e-4);valid=m&(cv2.blur(m.astype('f4'),(7,7))>.90)&(abs(smooth-broad)<.055)&(y>.18)&(y<.75);signal=np.clip(smooth-y,-.10,.12);dark=np.where(valid,signal,0);edge=(valid&(signal>max(.012,np.percentile(signal[valid],83)))).astype('u1')*255
# Hough segment orientation supports line families without assuming tile
# spacing. Avoid alpha boundaries via local covered-neighborhood gate.
lines=cv2.HoughLinesP(edge,1,np.pi/720,21,minLineLength=22,maxLineGap=5);angles=[];weights=[]
if lines is not None:
 for x,y,x1,y1 in lines[:,0]:
  a=np.arctan2(y1-y,x1-x);l=np.hypot(x1-x,y1-y);angles.append(a);weights.append(l)
assert len(angles)>=2,(len(angles),int(valid.sum()))
ang=np.asarray(angles);ww=np.asarray(weights);theta0=float(np.angle(np.sum(ww*np.exp(4j*ang)))/4);# periodic grid orientation, line direction axis u or v
train=valid&((np.floor(X/1.15).astype('i4')+2*np.floor(Z/1.15).astype('i4'))%3!=1);reserve=valid&~train
rng=np.random.default_rng(1372);i=np.flatnonzero(train);i=rng.choice(i,min(26000,len(i)),replace=False);x=X.ravel()[i];z=Z.ravel()[i];s=signal.ravel()[i];s=s-np.mean(s)
periods=np.arange(.55,1.75,.0125);defdummy=0
def fit_axis(v):
 # normalized weighted Fourier response gives phase of positive dark line
 # contrast. Mean-centered signal avoids bias from irregular mask.
 a=np.exp(-2j*np.pi*v[:,None]/periods[None,:]);c=(s[:,None]*a).mean(0);j=int(np.argmax(np.abs(c)));return float(np.abs(c[j])),float(periods[j]),float((-np.angle(c[j])/(2*np.pi))%1)
best=[]
for theta in np.linspace(theta0-.12,theta0+.12,19):
 u=x*np.cos(theta)+z*np.sin(theta);v=-x*np.sin(theta)+z*np.cos(theta);a=fit_axis(u);b=fit_axis(v);best.append((a[0]+b[0],theta,a,b))
score,theta,aa,bb=max(best,key=lambda z:z[0]);u=X*np.cos(theta)+Z*np.sin(theta);v=-X*np.sin(theta)+Z*np.cos(theta)
def measure(axis,pitch,phase,mask):
 t=abs((axis/pitch-phase+.5)%1-.5)*pitch;a=mask&(t<.043);b=mask&(t>.10)&(t<.23)
 if a.sum()<25 or b.sum()<25:return {'linePixels':int(a.sum()),'flankPixels':int(b.sum()),'darkLineContrast':None}
 return {'linePixels':int(a.sum()),'flankPixels':int(b.sum()),'darkLineContrast':float(signal[a].mean()-signal[b].mean())}
rows=[]
for name,coord,f in [('u',u,aa),('v',v,bb)]:
 amp,pitch,phase=f;tr=measure(coord,pitch,phase,train);rv=measure(coord,pitch,phase,reserve);qual=bool(rv['darkLineContrast'] is not None and rv['darkLineContrast']>.004 and rv['linePixels']>100)
 rows.append({'axis':name,'pitchM':pitch,'phase':phase,'training':tr,'reserved':rv,'qualifiedSpatialCandidate':qual})
# Add previous rejected candidate as comparison on same new reserved data.
prior=next(q for q in json.load(open(p/'paving-joints-486-fit.json'))['tiles'] if q['tile']=='tile-08');t0=prior['orientationRadians'];pu=X*np.cos(t0)+Z*np.sin(t0);pv=-X*np.sin(t0)+Z*np.cos(t0);before=[{'axis':b['axis'],'priorFit':b,'newReservedContrast':measure(pu if b['axis']=='u' else pv,b['pitchM'],b['phase'],reserve)} for b in prior['fits']]
img=np.uint8(np.clip(A[...,:3]*255,0,255));img[~valid]=0;overlay=img.copy()
for q,coord in zip(rows,[u,v]):
 if q['qualifiedSpatialCandidate']:
  t=abs((coord/q['pitchM']-q['phase']+.5)%1-.5)*q['pitchM'];l=valid&(t<.027);overlay[l]=np.uint8(.45*overlay[l]+np.array([255,80,30])*.55)
can=Image.new('RGB',(2*600,600),'#222');dr=ImageDraw.Draw(can)
for j,(v,label) in enumerate([(img,'Cross-station observed source color'),(overlay,'Measured candidate joint centers')]):
 I=Image.fromarray(v);I.thumbnail((600,570));can.paste(I,(j*600,0));dr.text((j*600+3,575),label,fill='white')
can.save(o/'joint-fit-1372-private.jpg',quality=93);rep={'houghSegments':len(angles),'houghDirectionDegModulo90':float(np.degrees(theta0)),'fittedDirectionDegModulo90':float(np.degrees(theta)),'orientationRadians':float(theta),'boundsXZ':[float(x0),float(z0),float(x0+W*step),float(z0+H*step)],'rows':rows,'priorTile08Comparison':before,'limits':'Dark narrow line Fourier fit from qualified cross-station train-only native actual source atlas; absolute geo alignment approximate, spatial reserves not separate camera. No selection or appearance reserve color used.'};(o/'joint-fit-1372-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
