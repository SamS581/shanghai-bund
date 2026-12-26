"""Extend world-aligned 2025 daytime sky using 20 calibrated TRAIN
original photographs, including three new south-facing cameras. Preserve
the verified earlier north appearance and physical illumination; only
newly supported angular source color/structure is a camera-visible
candidate. No appearance reserve pixels, no generated cloud texture."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104';q=d/'day-coverage-1342';g=q/'sfm-1349';s=q/'promenade-original-1348';o=d/'extended-native-sky-1375';o.mkdir(exist_ok=True);cv2.setNumThreads(2)
D=json.load(open(g/'prior-bundle-poses-1351-private.json'))['poses'];J=json.load(open(s/'south-registration-1358/poses-1358-private.json'));assert all(z['qualifiedCandidate'] for z in J.values());O={z['id']:d/'original-day-ground-1334'/z['filename'] for z in json.load(open(d/'original-day-ground-1334/manifest-private.json'))};N={z['id']:s/z['file'] for z in json.load(open(s/'manifest-original-1348-private.json')) if z['role']=='train-candidate'};assert len(O)==6 and len(N)==14
for i,v in J.items():D['south/new-'+str(i).zfill(2)+'.jpg']=v
# Conservative actual source sky lower boundaries at 768-width coordinates.
# All old masks retain earlier proven source-only polygons. New sky bounds
# deliberately pass well above actual buildings, lamps and trees.
oldPoly={0:[[0,0],[767,0],[767,170],[660,191],[275,200],[210,127],[0,95]],1:[[0,0],[767,0],[767,80],[700,87],[675,182],[232,192],[177,130],[0,92]],2:[[0,0],[767,0],[767,90],[700,110],[625,165],[220,202],[167,140],[0,95]],3:[[0,0],[767,0],[767,90],[700,120],[610,190],[215,197],[155,140],[0,100]],4:[[0,0],[767,0],[767,85],[702,100],[645,175],[245,195],[177,137],[0,92]],5:[[0,0],[767,0],[767,172],[660,182],[245,195],[180,135],[0,95]]}
bounds={
 'new-00':[36,50,100,170,178,160,173],
 'new-01':[200,202,200,157,104,127,140],
 'new-03':[185,190,185,140,135,125,130],
 'new-04':[190,180,100,123,125,142,150],
 'new-05':[170,100,125,130,139,170,190],
 'new-06':[160,100,150,150,170,185,190],
 'new-08':[180,175,151,160,140,150,180],
 'new-09':[195,200,148,165,145,118,130],
 'new-10':[200,205,190,140,158,103,65],
 'new-11':[195,200,208,200,160,112,140],
 'new-13':[125,140,153,191,198,210,200],
 'south-00':[230,212,160,185,180,112,79],
 'south-01':[220,209,155,181,172,91,95],
 'south-03':[230,210,144,185,179,123,84]}
W,H=4096,2048;Y,X=np.mgrid[:H//2,:W].astype('f4');az=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1).astype('f4');shape=ray.shape[:2]
rows=[];proof=Image.new('RGB',(4*300,5*245),'#222');dr=ImageDraw.Draw(proof)
def load(name,z):
 f=O[z['id']] if z['id'] in O else N[z['id']];im=cv2.imread(str(f));assert im is not None and im.shape[:2]==(3024,4032);im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);# angular map is lower angular density than original 4032 source
 im=cv2.resize(im,(2016,1512),interpolation=cv2.INTER_AREA).astype('f4')/255;h,w=im.shape[:2]
 if 'old-' in name:poly=oldPoly[int(Path(name).stem.split('-')[-1])]
 else:
  key=('south-'+Path(name).stem.split('-')[-1]) if name.startswith('south') else Path(name).stem;ys=bounds[key];poly=[[0,0],[768,0]]+[[x,y] for x,y in zip(np.linspace(768,0,7),ys[::-1])]
 ma=np.zeros((h,w),'u1');cv2.fillPoly(ma,[np.int32(np.asarray(poly)*[w/768,h/576])],1);lum=im@np.array([.2126,.7152,.0722]);M=(ma>0)&(lum>.58)&(im.max(-1)-im.min(-1)<.19)&(im[...,2]>im[...,0]-.09);M=cv2.erode(M.astype('u1'),np.ones((11,11),'u1'))>0;return im,M
def project(z,im,M):
 h,w=M.shape;fx,fy,cx,cy=np.asarray(z['Knormalized'])*[w,h,w,h];k1,k2=z['radial'];P=ray@np.asarray(z['R'],'f4').T;a=P[...,:2]/np.maximum(P[...,2,None],.08);r2=(a*a).sum(-1);f=1+k1*r2+k2*r2*r2;u=(a[...,0]*f*fx+cx-.5).astype('f4');v=(a[...,1]*f*fy+cy-.5).astype('f4')
 c=cv2.remap(im,u,v,cv2.INTER_LINEAR);ma=cv2.remap(M.astype('u1'),u,v,cv2.INTER_NEAREST)>0;dist=cv2.distanceTransform(M.astype('u1'),cv2.DIST_L2,3);dd=cv2.remap(dist,u,v,cv2.INTER_LINEAR);ok=ma&(P[...,2]>.08)&(el>.025);wgt=np.minimum(dd/100,1)*np.maximum(P[...,2],0)**3*ok;return c,wgt,ok
S=np.zeros(ray.shape,'f4');T=np.zeros(shape,'f4')
for j,(name,z) in enumerate(D.items()):
 im,ma=load(name,z);c,w,ok=project(z,im,ma);S+=c*w[...,None];T+=w;rows.append({'source':name,'nativeSkyMaskPixelsAtHalfRes':int(ma.sum()),'angularSamples':int(ok.sum())});print(rows[-1],flush=True);I=np.uint8(im*255);I[~ma]=np.uint8(I[~ma]*.23);tile=Image.fromarray(I);tile.thumbnail((300,225));x=j%4*300;y=j//4*245;proof.paste(tile,(x,y));dr.text((x+3,y+226),name,fill='white')
avg=S/np.maximum(T[...,None],1e-8);best=np.zeros_like(S);bestw=np.zeros(shape,'f4');count=np.zeros(shape,'u1');sum0=np.zeros_like(S);tot=np.zeros(shape,'f4')
for name,z in D.items():
 im,ma=load(name,z);c,w,ok=project(z,im,ma);agree=ok&(abs(c-avg).mean(-1)<.075);count+=agree;w*=agree;sum0+=c*w[...,None];tot+=w;take=w>bestw;best[take]=c[take];bestw[take]=w[take]
strong=(count>=2)&(tot>.035);obs=.78*best+.22*sum0/np.maximum(tot[...,None],1e-8);dist=cv2.distanceTransform(strong.astype('u1'),cv2.DIST_L2,5);alpha=np.clip(dist/45,0,1)*strong
old=cv2.imread(str(d/'native-day-sky-1324/native-cloud-detail-1325.png'));old=cv2.cvtColor(old,cv2.COLOR_BGR2RGB).astype('f4')/255;old=cv2.resize(old,(W,H),interpolation=cv2.INTER_CUBIC);oldM=cv2.imread(str(d/'native-day-sky-1324/observed-sky-support-1324.png'),0);oldM=cv2.resize(oldM,(W,H),interpolation=cv2.INTER_LINEAR).astype('f4')/255;new=strong&(oldM[:H//2]<.15)
# Preserve old selected north support; blend newly observed directional
# appearance and existing inferred remainder smoothly in linear space.
alpha*=1.-.85*oldM[:H//2]
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def srgb(a):return np.where(a<=.0031308,12.92*a,1.055*np.maximum(a,0)**(1/2.4)-.055)
res=old.copy();res[:H//2]=srgb(lin(np.clip(old[:H//2],0,1))*(1-alpha[...,None])+lin(obs)*alpha[...,None]);Image.fromarray(np.uint8(np.clip(res,0,1)*255+.5)).save(o/'extended-day-sky-1375.png');mask=np.zeros((H,W),'u1');mask[:H//2]=np.uint8(np.clip(alpha,0,1)*255);Image.fromarray(mask).save(o/'new-support-1375.png');proof.save(o/'source-masks-1375-private.jpg',quality=90)
rep={'sourceRows':rows,'newWorldAngularTwoViewSamplesOutsidePrior':int(new.sum()),'allTwoViewAngularSamples':int(strong.sum()),'resolution':[W,H],'limits':'20 public original TRAIN photos, calibrated radial world directions; observed angular sky only, previous verified camera sky outside support; physical lighting/water remains previous, no exact simultaneous cloud state or appearance reserve validation claimed.'};(o/'extended-sky-1375-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
