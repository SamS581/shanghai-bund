"""Fixed independent actual dusk source-camera comparison of spatial
lamp-energy redistribution. Source material classes defined from known
metric ground geometry and frozen stripe bands; centered log luminance
measures spatial lighting separately from average albedo/scene exposure.
No reserve fit. Novel walking comparison also reported.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399');r=p/'holdout-1408';d=p/'actual-lamps-1465';Q={q['case']:q for q in json.load(open(r/'cases-private.json'))};G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];F={q['tile']:q for q in json.load(open(p/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(p/'stripe-1402/route-stripes-1402-public.json'))['tiles']};T={q['tile']:q for q in json.load(open(p/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};rows=[];imgs=[]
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
 return {'light':mask&valid&~near&~dark,'dark':mask&valid&~near&dark}
def loglum(A):return np.log(np.maximum(lin(A)@np.array([.2126,.7152,.0722]),.003))
for k in list(Q)+['walk-central-dusk']:
 fs=[d/(k+'-'+v+'-oidn.png') for v in ('off','normalized-lamps')]
 if not all(f.exists() for f in fs):continue
 A=[np.asarray(Image.open(f).convert('RGB'),'f4')/255 for f in fs];row={'case':k,'actual':True,'walkingEye':k not in Q,'meanAbsChange':float(abs(A[0]-A[1]).mean())}
 if k in Q:
  ref=Image.open(r/(k+'-ref-private.png')).convert('RGB');R=np.asarray(ref,'f4')/255;mask=np.asarray(Image.open(r/(k+'-mask.png')))>0;a=float(abs(A[0][mask]-R[mask]).mean());b=float(abs(A[1][mask]-R[mask]).mean());row['fixedWholeGround']={'pixels':int(mask.sum()),'priorMAE':a,'candidateMAE':b,'relativeRGBReductionPct':100*(1-b/max(a,1e-8))};row['materialSeparatedLighting']={}
  for name,m in field_masks(Q[k],mask).items():
   if m.sum()<250:continue
   a0=loglum(R[m]);a0-=np.median(a0);L=[]
   for x in A:
    z=loglum(x[m]);z-=np.median(z);L.append(float(np.median(abs(a0-z))))
   row['materialSeparatedLighting'][name]={'pixels':int(m.sum()),'priorMedianCenteredLogLumaError':L[0],'candidateMedianCenteredLogLumaError':L[1],'relativeReductionPct':100*(1-L[1]/max(L[0],1e-8))}
  imgs.append((k,[ref,Image.fromarray(np.uint8(A[0]*255+.5)),Image.fromarray(np.uint8(A[1]*255+.5))],['actual source','prior physical','normalized physical lamps']))
 else:imgs.append((k,[Image.fromarray(np.uint8(z*255+.5))for z in A],['prior walk','normalized physical lamps']))
 rows.append(row);print(row,flush=True)
proof=Image.new('RGB',(1536,max(1,len(imgs))*370),'#222');g=ImageDraw.Draw(proof)
for i,(k,ims,labs) in enumerate(imgs):
 for j,(im,label) in enumerate(zip(ims,labs)):
  im.thumbnail((512,345));proof.paste(im,(j*512,i*370));g.text((j*512+4,i*370+347),k+' '+label,fill='white')
proof.save(d/'actual-lamp-comparison-1465-private.jpg',quality=94);(d/'evaluation-1465-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual physical source reserve renders and translated walking eye. Fixed material-separated mask allows relative spatial irradiance evaluation; source lighting and occlusions remain approximate. No whole-photo reserve used for fit.'},indent=2))
