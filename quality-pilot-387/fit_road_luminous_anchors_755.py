"""Identify stationary warm luminous points near lower-street sidewalks.
Training-camera ray intersection votes on a bounded spatial grid, no
holdout images. Bright moving car lights removed by elevation and lateral
constraints; false match to facade illumination remains possible and
requires visual training overlays."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
cv2.setNumThreads(1);p=Path('quality-pilot-387');out=p/'street-lights-755';out.mkdir(exist_ok=True);R=np.array(json.load(open(p/'central-road-728/mapped-cross-sections-728-private.json')));zv=np.arange(-35.,128.01,.35);yv=np.arange(2.8,8.2,.35);ov=np.arange(.2,3.3,.45);Z,Y,O=np.meshgrid(zv,yv,ov,indexing='ij');z=Z.ravel();height=Y.ravel();off=O.ravel();g=np.interp(z,R[:,0],R[:,3]);P=np.concatenate([np.c_[np.interp(z,R[:,0],R[:,2])+off,g+height,z],np.c_[np.interp(z,R[:,0],R[:,1])-off,g+height,z]]).astype('f4');side=np.repeat([1,-1],len(z));poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -70<q['cameraLocalM'][2]<174];votes=np.zeros(len(P),'i2');sumw=np.zeros(len(P),'f4');valid=np.zeros(len(P),'i2');zmin=np.full(len(P),999.,'f4');zmax=np.full(len(P),-999.,'f4')
for q in poses:
 C=np.array(q['cameraLocalM']);X=(P-C)@np.array(q['rotationCameraToWorld']);d=np.linalg.norm(X,axis=1);u=np.arctan2(X[:,0],-X[:,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(X[:,1]/d,-1,1))/np.pi
 # prepared RGB is actual source, 2K equirect; subpixel bloom footprint
 im=np.array(Image.open(Path('capture/train')/(q['id']+'-rgb.webp')).convert('RGB'),dtype='f4')/255;R0,G,B=im.transpose(2,0,1);warm=np.maximum(0,np.minimum(R0,G*1.13)-.58)*np.clip((R0-B+.04)/.20,0,1);warm=cv2.dilate(warm,np.ones((3,3),'u1'));xx=np.clip((u*im.shape[1]).astype(int),0,im.shape[1]-1);yy=np.clip((v*im.shape[0]).astype(int),0,im.shape[0]-1);a=warm[yy,xx];s=(d<60)&(d>8)&(abs(P[:,2]-C[2])<44);voted=s&(a>.105);votes+=voted;valid+=s;sumw+=np.where(voted,a,0);zmin[voted]=np.minimum(zmin[voted],C[2]);zmax[voted]=np.maximum(zmax[voted],C[2])
sel=(votes>=5)&(zmax-zmin>=12)&(votes/np.maximum(valid,1)>.13)
cand=np.where(sel)[0];quality=sumw/np.sqrt(np.maximum(valid,1));order=cand[np.argsort(-quality[cand])];chosen=[]
for i in order:
 if any(np.linalg.norm(P[i]-P[j])<2.8 for j in chosen):continue
 chosen.append(int(i))
 if len(chosen)>=35:break
rows=[{'centerXYZ':P[i].tolist(),'side':int(side[i]),'independentBrightViews':int(votes[i]),'eligibleViews':int(valid[i]),'cameraSpanM':float(zmax[i]-zmin[i]),'meanWarmVote':float(sumw[i]/votes[i])} for i in chosen]
r={'trainingCameras':len(poses),'testedWorldLocations':len(P),'crossSupportedGridPoints':len(cand),'candidateAnchors':len(rows),'rows':rows,'limits':'Warm luminous multi-view training ray votes within bounded lower-street elevation/sidewalk volume. No guarantee point is an actual lamp rather than facade light; inspect independent source overlays.'};(out/'anchors-private.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'},flush=True);print(rows,flush=True)
for c in json.load(open(p/'central-road-718/manifest.json'))['sources']:
 if c['key'] not in ['view-15','view-40','view-60','view-100']:continue
 im=Image.open(p/'central-road-718'/(c['key']+'.jpg')).convert('RGB');w,h=im.size;f=c['intrinsicsNormalized'][0];C=np.array(c['cameraWorldM']);R0=np.array(c['rotationWorldToCamera']);draw=ImageDraw.Draw(im)
 for i,q in enumerate(rows):
  Y=(np.array(q['centerXYZ'])-C)@R0.T
  if Y[2]<=0:continue
  u=(.5+f*Y[0]/Y[2])*w;v=(.5+f*Y[1]/Y[2])*h
  if 0<u<w and 0<v<h:
   draw.ellipse((u-7,v-7,u+7,v+7),outline='cyan' if q['side']==1 else 'yellow',width=3);draw.text((u+8,v-8),str(i),fill='white')
 im=im.crop((0,int(h*.27),w,int(h*.71)));im.thumbnail((1400,800));im.save(out/(c['key']+'-lamp-overlay-private.jpg'),quality=92)
