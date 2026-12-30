"""Known mapped Magnolia roof center as same-calibration wide-baseline depth check.
No use of target held marks to change fit. Control source-only roof estimate,
compare existing exact native footprint and known architect height; no correction."""
import json,zipfile,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,label
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=json.load(open('magnolia-face11-prior-q79-actual-audit-private.json'))['camera'];ROT=Rotation.from_euler('xyz',C['rotation']);W,H=800,640;F=W*C['lens']/36
M=json.load(open('magnolia-public-map-native-private.json'));N=json.load(open('magnolia-native-exact-mesh-material-private.json'));base=np.asarray(M['footprintNativeXY']);v=np.array(N['vertices']);print('native vertex structure',v.shape)
marks=[];contact=Image.new('RGB',(3*400,3*340));draw=ImageDraw.Draw(contact)
for k,i in enumerate([64,68,74,80,84,88,96,100,104]):
 im=Image.open(f'CP1370-source-train-{i}-north-context-private.png').convert('RGB');a=np.asarray(im,dtype=np.float32)/255;x0,x1,y0,y1=330,450,180,235
 block=a[y0:y1,x0:x1];sky=np.median(a[160:172,x0:x1].reshape(-1,3),axis=0);m=np.mean(sky-block,axis=-1)>.065;m=binary_closing(m,iterations=1);lab,n=label(m);counts=np.bincount(lab.ravel());counts[0]=0;yy,xx=np.where(lab==np.argmax(counts));top=float(np.quantile(yy,.06));band=yy<=top+9;left=float(np.quantile(xx[band],.04));right=float(np.quantile(xx[band],.96));p=[x0+(left+right)/2,y0+top];marks.append((i,p));paint=ImageDraw.Draw(im);x,y=p;paint.ellipse((x-4,y-4,x+4,y+4),outline='lime',width=2);x=k%3*400;y=k//3*340;contact.paste(im.resize((400,320)),(x,y+20));draw.text((x+5,y+2),f'{i} TRAIN',fill='white')
contact.save('CP1370-magnolia-depth-control-train-private.jpg',quality=95)
def cam(i):return B@np.asarray(P[i]['cameraLocalM'])
def direction(p):
 x,y=p;d=ROT.apply(np.array([(x+.5-W/2)/F,(H/2-y-.5)/F,-1.]));return d/np.linalg.norm(d)
def project(p,i):
 a=ROT.inv().apply(np.asarray(p)-cam(i));return np.array([W/2-.5+F*a[0]/-a[2],H/2-.5-F*a[1]/-a[2]])
A=[];D=[]
for i,p in marks:
 vdir=direction(p);a=np.eye(3)-np.outer(vdir,vdir);A.append(a);D.append(a@cam(i))
p0=np.linalg.lstsq(np.vstack(A),np.concatenate(D),rcond=None)[0];res=lambda p:np.concatenate([project(p,i)-v for i,v in marks]);fit=least_squares(res,p0,loss='soft_l1',f_scale=2);e=np.linalg.norm(res(fit.x).reshape(-1,2),axis=-1)
# Native known roof / footprint. Native mesh may contain extra projected texture
# faces; use public mapped horizontal ring and official total height separately.
cent=base.mean(axis=0);out=dict(controlOfficialHeightM=M['officialHeightM'],roofEstimateWorld=fit.x.tolist(),sourceControlTrainMedianPx=float(np.median(e)),sourceControlTrainP90Px=float(np.quantile(e,.9)),mappedFootprintCentroidHorizontalResidualM=float(np.linalg.norm(fit.x[:2]-cent[:2])),sourceEstimatedRoofDatumM=float(fit.x[2]),sourceDepthToControlM=float(np.median([np.linalg.norm(fit.x-cam(i))for i,p in marks])),mappedHorizontalDepthToControlM=float(np.median([np.linalg.norm(cent[:2]-cam(i)[:2])for i,p in marks])),marks=[dict(row=i,observed=p,projected=project(fit.x,i).tolist())for i,p in marks],limits='Diagnostic known roof midpoint control; roof midpoint not necessarily footprint centroid, official total height not exact local datum. Do not calibrate or rescale unknown tower targets from this one control.')
Path('CP1370-magnolia-known-depth-control-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('marks','roofEstimateWorld')})
