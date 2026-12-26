"""Calibrate a bounded projected optical-support diagnostic from actual
native metric foliage voxels and source semantic silhouettes. Fit only
TRAIN-role fit cameras, reserve other TRAIN-role cameras, and never use
whole appearance holdouts. This is an approximate geometric coverage
model (not physical leaf transmittance or actual scene rendering).
It informs whether sparse individual-leaf volume can plausibly cover
observed canopy instead of relying on a hand-picked density.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import minimize_scalar
p=Path('quality-pilot-387');d=p/'route-native-canopy-1410';o=d/'optical-support-1451';o.mkdir(exist_ok=True);V=np.load(d/'route-corroborated-canopy-1410-private.npz')['positions'];Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];cv2.setNumThreads(1);H=512;W=1024;E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rng=np.random.default_rng(1451)
def project(q):
 C=np.asarray(q['cameraLocalM'],'f4');idx=np.flatnonzero((abs(V[:,2]-C[2])<65));D=(V[idx]-C)@np.asarray(q['rotationCameraToWorld'],'f4');dist=np.linalg.norm(D,axis=1);lat=np.arcsin(np.clip(D[:,1]/np.maximum(dist,1e-7),-1,1));u=np.mod(np.arctan2(D[:,0],-D[:,2])/(2*np.pi),1.)*W;v=(.5-lat/np.pi)*H;ok=(dist>3.0)&(dist<65)&(abs(lat)<1.25)&(v>2)&(v<H-2);u=np.int32(np.floor(u[ok]+.5))%W;v=np.clip(np.int32(np.floor(v[ok]+.5)),0,H-1);dist=dist[ok];lat=lat[ok]
 # Project 0.25m-radius support; latitude correction for spherical
 # camera image, small cells approximated by bounded equal-area disks.
 rad=np.clip(np.rint(.25*W/(2*np.pi*dist*np.sqrt(np.maximum(np.cos(lat),.4)))),1,13).astype('i4')
 dens=np.zeros((H,W),'f4')
 for r in np.unique(rad):
  a=np.zeros((H,W),'f4');s=rad==r;np.add.at(a,(v[s],u[s]),1.);J,K=np.mgrid[-r:r+1,-r:r+1];kernel=np.float32(J*J+K*K<=(r+.25)**2)
  a=np.concatenate([a[:,-r:],a,a[:,:r]],axis=1);b=cv2.filter2D(a,-1,kernel,borderType=cv2.BORDER_CONSTANT);dens+=b[:,r:-r]
 return dens
rows=[];hist=[]
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM']);tile=next((t['tile']for t in G['tiles']if t['boundsXZ'][1]<=C[2]<t['boundsXZ'][3]),'outside')
 lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));L=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);dens=project(q);eligible=np.isin(L,[8,10])&(dens>0)
 # Mask source semantic segmentation boundaries where resizing can
 # shift labels by one low-resolution pixel; use full labels in both
 # train and reserve, not photo pixels. Preserve actual sky negative.
 edge=cv2.morphologyEx(np.uint8(L==8),cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))>0;eligible&=~edge
 if eligible.sum()<300:continue
 n=np.minimum(np.rint(dens[eligible]).astype('i4'),45);g=(L[eligible]==8);pos=np.bincount(n,weights=g.astype('f4'),minlength=46);tot=np.bincount(n,minlength=46)
 role='reserve' if i%4==1 else 'fit'
 hist.append((tile,role,pos,tot));rows.append({'cameraOrdinal':i,'tile':tile,'role':role,'projectedValidVegetationSkyPixels':int(eligible.sum()),'sourceVegetationFraction':float(g.mean()),'projectedSupportMean':float(dens[eligible].mean())})
 if i%24==0:print('1451',i,int(eligible.sum()),flush=True)
D=np.arange(46,dtype='f8')
def shape(k):return np.clip(1-np.exp(-k*D),1e-6,1-1e-6)
def score(k,pos,tot):
 a=shape(k);return float(np.sum(pos*(1-a)**2+(tot-pos)*a*a)/max(tot.sum(),1.))
def agg(items):
 return sum((a for _,_,a,_ in items),np.zeros(46)),sum((b for _,_,_,b in items),np.zeros(46))
def fit(items):
 pos,tot=agg(items);return float(minimize_scalar(lambda k:score(k,pos,tot),bounds=(.02,4.),method='bounded').x)
train=[q for q in hist if q[1]=='fit'];res=[q for q in hist if q[1]=='reserve'];globalK=fit(train);prior=.25 # illustrative uniform optical density, not actual existing Blender canopy
rep=[]
for t in [q['tile']for q in G['tiles']]:
 tr=[q for q in train if q[0]==t];te=[q for q in res if q[0]==t]
 if len(tr)<4 or len(te)<2:continue
 pos,tot=agg(te);local=fit(tr);gs=score(globalK,pos,tot);ls=score(local,pos,tot);p0=score(prior,pos,tot);qual=(len(te)>=2 and ls<gs*.98)
 rep.append({'tile':t,'fitCameraCount':len(tr),'reserveCameraCount':len(te),'reservedPixels':int(tot.sum()),'fitExtinctionParameter':local,'reservedBrierGlobal':gs,'reservedBrierLocal':ls,'reservedBrierIllustrativeUniform':p0,'qualifiedLocalExtinction':qual})
pos,tot=agg(res)
R={'voxelRadiusM':.25,'fitCameraCount':len(train),'reserveCameraCount':len(res),'fitEstimatedGlobalExtinction':globalK,'reserveEligiblePixels':int(tot.sum()),'reserveBrierFitted':score(globalK,pos,tot),'reserveBrierIllustrativeUniform':score(prior,pos,tot),'localQualifiedTiles':sum(q['qualifiedLocalExtinction']for q in rep),'tiles':rep,'limits':'Observed semantic vegetation vs sky inside measured projected support only; class mask resolution and geometry selection bias. Projected disks are approximate, no physical scene occlusion or true per-leaf transmittance/leaf area measurement. Fit camera reserve is within TRAIN-role geometry network; whole appearance reserves excluded. Actual render validation required.'};(o/'optical-support-1451-public.json').write_text(json.dumps(R,indent=2));(o/'camera-aggregate-1451-private.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(o/'optical-histograms-1451-private.npz',fitPos=agg(train)[0],fitTotal=agg(train)[1],reservePos=pos,reserveTotal=tot)
im=Image.new('RGB',(900,460),'#222');g=ImageDraw.Draw(im);g.text((8,8),'Actual source semantic vegetation inside metric projected foliage support',fill='white')
for i in range(1,13):
 x=50+i*64;y=395;rr=pos[i]/max(tot[i],1);hh=shape(globalK)[i];h0=shape(prior)[i]
 for j,(v,col) in enumerate([(rr,'#65c997'),(hh,'#f7b15b'),(h0,'#888888')]):g.rectangle((x+j*17,y-int(v*330),x+j*17+14,y),fill=col)
 g.text((x,y+5),str(i),fill='white')
g.text((7,428),'green independent source | orange fitted projection coverage | gray illustrative sparse support model',fill='white');im.save(o/'optical-support-1451-private.jpg',quality=94);print(R,flush=True)
