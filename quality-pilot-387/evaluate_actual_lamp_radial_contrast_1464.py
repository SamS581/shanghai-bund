"""Fixed independent actual dusk source-camera comparison of spatial
lamp-energy redistribution. Source material classes defined from known
metric ground geometry and frozen stripe bands; centered log luminance
measures spatial lighting separately from average albedo/scene exposure.
No reserve fit. Novel walking comparison also reported.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399');r=p/'holdout-1408';d=p/'radial-actual-1464';d.mkdir(exist_ok=True);Q={q['case']:q for q in json.load(open(r/'cases-private.json'))};G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];F={q['tile']:q for q in json.load(open(p/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(p/'stripe-1402/route-stripes-1402-public.json'))['tiles']};T={q['tile']:q for q in json.load(open(p/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};rows=[];imgs=[]
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def field_masks(q,mask):
 W,H=q['resolution'];fx,fy,cx,cy=q['intrinsics'];Y,X=np.mgrid[:H,:W];ray=np.stack([(X+.5-cx)/fx,(Y+.5-cy)/fy,np.ones((H,W))],-1)@np.asarray(q['rotationWorldToCamera']);C=np.asarray(q['cameraWorldM']);t=(C[1]-gy(C[0],C[2]))/np.maximum(-ray[...,1],.02)
 for _ in range(5):
  P=C+t[...,None]*ray;t=(C[1]-gy(P[...,0],P[...,2]))/np.maximum(-ray[...,1],.02)
 P=C+t[...,None]*ray;X=P[...,0];Z=P[...,2];valid=np.zeros(mask.shape,bool);dark=np.zeros(mask.shape,bool);near=np.zeros(mask.shape,bool)
 for a in G['tiles']:
  tile=a['tile'];b=B.get(tile);ff=F[tile];anc=T.get(tile);z0,z1=a['boundsXZ'][1::2];zone=(Z>=z0)&(Z<z1)
  if not b or not b['qualifiedBandCandidate']:continue
  bands=[(q['candidateStartVM'],q['candidateEndVM']) for q in anc['bands']] if anc else [(q['centerVM']-q['widthM']/2,q['centerVM']+q['widthM']/2) for q in b['bands']]
  th=ff['orientationRadians'];V=-np.sin(th)*X+np.cos(th)*Z;U=np.cos(th)*X+np.sin(th)*Z;valid|=zone
  for lo,hi in bands:dark|=zone&(V>lo+.12)&(V<hi-.12);near|=zone&((abs(V-lo)<.12)|(abs(V-hi)<.12))
  for k,v in enumerate([U,V]):
   g=next((q for q in ff['axes'] if q['axis']==k),{})
   if g.get('qualifiedWorldGrid'):near|=zone&(abs((v/g['pitchM']-g['phase']+.5)%1-.5)*g['pitchM']<.055)
 return {'light':mask&valid&~near&~dark,'dark':mask&valid&~near&dark},X,Z
def loglum(A):return np.log(np.maximum(lin(A)@np.array([.2126,.7152,.0722]),.003))

L=np.asarray(json.load(open(Path('quality-pilot-387/lamp-emitter-audit-542-private.json')))['rows'],dtype=object)
lamp=np.array([q['lightPosition']for q in L],dtype='f4');lampXZ=lamp[:,[0,1]]*[1,-1]
for k in ('reserve-00','reserve-02','reserve-04','reserve-06'):
 ref=np.asarray(Image.open(r/(k+'-ref-private.png')).convert('RGB'),'f4')/255;mask=np.asarray(Image.open(r/(k+'-mask.png')).convert('L'))>0;fields,X,Z=field_masks(Q[k],mask);dist=np.full(mask.shape,np.inf,'f4')
 for x,z in lampXZ:dist=np.minimum(dist,np.hypot(X-x,Z-z).astype('f4'))
 files={'prior':p/'actual-1437'/(k+'-off-oidn.png'),'duskCalibrated':p/'actual-1437'/(k+'-calibrated-oidn.png'),'relativeLamps':p/'actual-lamps-1442'/(k+'-spatial-lamps-oidn.png')};A={'actualSource':ref}
 scale=p/'actual-lamps-1460'/(k+'-effective-lamps-oidn.png')
 if scale.exists():files['effectiveLights']=scale
 for name,f in files.items():
  if f.exists():A[name]=np.asarray(Image.open(f).convert('RGB'),'f4')/255
 for name,m in fields.items():
  n=m&(dist>=2)&(dist<=4);f=m&(dist>=6)&(dist<=9)
  if n.sum()<150 or f.sum()<150:continue
  val={v:float(np.median(loglum(a[n]))-np.median(loglum(a[f])))for v,a in A.items()};rows.append({'case':k,'material':name,'nearPixels':int(n.sum()),'farPixels':int(f.sum()),'nearFarLogContrast':val,'candidateAbsContrastErrors':{k:float(abs(v-val['actualSource']))for k,v in val.items()if k!='actualSource'}})
rep={'rows':rows,'nearHorizontalM':[2,4],'farHorizontalM':[6,9],'limits':'Actual independently held-out source and physical scene comparison of same-material nearest-lamp-distance radial contrast, approximate ground geometry and fixed static masks. No source appearance fit from these reserves. Shadow/occlusion/color differences remain. Use as validation only.'}
(d/'radial-actual-1464-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
