"""Conservative source appearance comparison on fixed native longitudinal station.
No raw source texture baked; only remove source prior mask where coarse clean
training corroboration supports rejecting dark atlas fragments. Existing fallback
physical granite remains; this is not measured albedo or exact registration."""
import json,zipfile,io,numpy as np,collections,hashlib
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
N=json.load((P/'nearfield-seat-wall-exact-native-meshes-private.json').open())['objects'][0];V=np.array(N['vertices']).reshape(-1,2,3);mid=V.mean(1);u=np.linspace(0,1,len(mid))
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
def sample(role,marks,cams,pattern):
 C={q['row']:q for q in cams};out=[]
 for k,pts in marks.items():
  row=int(k);p=poses[row];c=C[row];assert p['role']==c['role']==role
  im=np.asarray(Image.open(P/pattern.format(row=row,role=role)).convert('RGB'),float)/255
  sem=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))))
  O=B@np.asarray(c['cameraLocalM']);A=np.asarray(c['nativeFrame']);v=(mid-O)@A.T;pp=np.asarray(c['principal'])+c['focal']*v[:,:2]/v[:,2:];ix=np.argsort(pp[:,0]);xx=pp[ix,0]
  for a,t,b in pts:
   if a<xx.min()+2 or a>xx.max()-2:continue
   # Use only middle of visibly exposed manually traced wall front, excluding cap/base and transient classes.
   py=(t+b)/2;x,y=np.meshgrid(np.arange(round(a)-3,round(a)+4),np.arange(round(py)-2,round(py)+3))
   if b-t<9:continue
   ray=np.stack([(x+.5-c['principal'][0])/c['focal'],(y+.5-c['principal'][1])/c['focal'],np.ones_like(x)],-1)@A;ray=ray@B;ray/=np.linalg.norm(ray,axis=-1)[...,None];l=ray@np.asarray(p['rotationCameraToWorld']);th=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));h,w=sem.shape
   lab=sem[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),(((th/(2*np.pi)+.5)%1)*w).astype(int)]
   rgb=im[y,x];static=np.isin(lab,(0,1,2,3,9))&(np.ptp(rgb,axis=-1)<.12)&(rgb.mean(-1)>.035)&(rgb.mean(-1)<.86)
   if static.sum()<20:continue
   col=np.median(rgb[static],axis=0);spread=np.median(abs(rgb[static]-col))
   if spread>.065:continue
   U=float(np.interp(a,xx,u[ix]));binid=min(7,int(U*8));out.append(dict(row=row,U=U,bin=binid,RGB=col.tolist(),staticCount=int(static.sum()),spread=float(spread)))
 return out
def paired(D):
 return {k:[[float((np.array(a)+np.array(b))[0]/2),float(a[1]),float(b[1])]for a,b in zip(v['top'],v['base'])]for k,v in D['rows'].items()}
train1=sample('train',paired(json.load((P/'nearfield-seat-wall-train-marks-private.json').open())),json.load((P/'nearfield-heritage-train-cameras-private.json').open()),'nearfield-heritage-{row}-{role}-private.jpg')
train2=sample('train',json.load((P/'nearfield-seat-relative-train-marks-private.json').open())['rows'],json.load((P/'nearfield-wall-relative-train-cameras-private.json').open()),'nearfield-wall-relative-{row}-{role}-private.jpg')
train=train1+train2
atlas=np.asarray(Image.open(P/'native-seat-front-atlas-private.jpg').convert('RGB'),float)/255;mask=np.asarray(Image.open(P/'native-seat-front-mask-private.png').convert('L'))>128;H,W=mask.shape;candidate=mask.copy();bins=[]
for k in range(8):
 q=[r for r in train if r['bin']==k];by=collections.defaultdict(list)
 for r in q:by[r['row']].append(r['RGB'])
 A=np.array([np.median(x,axis=0)for x in by.values()]);group=len(A)
 if group<3:continue
 median=np.median(A,axis=0);err=np.mean(abs(A-median),axis=-1);good=err<=.075
 if good.sum()<3 or good.mean()<.70:continue
 med=np.median(A[good],axis=0);x0,x1=k*W//8,(k+1)*W//8;local=mask[:,x0:x1];a=atlas[:,x0:x1]
 # Conservative suspect dark color fragment under independently observed gray stone.
 # Only mask pixels markedly darker than training median and hue/difference disagreement.
 suspect=local &((med.mean()-a.mean(-1))>.10)&(np.mean(abs(a-med),axis=-1)>.12)
 candidate[:,x0:x1][suspect]=False
 bins.append(dict(bin=k,trainingViews=group,corroborating=int(good.sum()),trainingMedianRGB=med.tolist(),removedTexels=int(suspect.sum()),initialObservedTexels=int(local.sum()),sourceAppearanceMAD=float(np.median(err))))
Image.fromarray(np.uint8(candidate*255)).save(P/'native-seat-front-cleaner-mask-candidate-private.png')
D=dict(trainingSamples=train,bins=bins,originalObservedTexels=int(mask.sum()),candidateObservedTexels=int(candidate.sum()),removedTexels=int(mask.sum()-candidate.sum()),limits='Source patch corroboration is coarse longitudinal appearance only, no exact albedo/geometry fit. Only remove clearly dark suspect prior-mask texels; existing physically shaded fallback unchanged. Frozen mask before held source.')
(P/'native-seat-stone-source-training-frozen-private.json').write_text(json.dumps(D,indent=2));print('samples',len(train),'bins',[(x['bin'],x['corroborating'],x['removedTexels'])for x in bins],'removed',D['removedTexels'],'prior',D['originalObservedTexels'])
