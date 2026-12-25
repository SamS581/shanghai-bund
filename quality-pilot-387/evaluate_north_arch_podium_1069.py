"""Actual held-out native-camera RGB comparisons for two separate northern
geometry candidates. Fixed source crown contours and frozen original
target-object projection intersected with conservative source sky/building
labels; no dynamic pixels fitted or evaluated. Whole images descriptive."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import minimum_filter
from pathlib import Path
p=Path(__file__).resolve().parent;src=p/'north-context-1016';d=p/'north-arch-1058-actual';audit=src/'geometry-audit-1061';V=[q for q in json.load(open(src/'views-1016-private.json')) if q['role']=='holdout'];G=json.load(open(src/'actual-north-context-1029-private.json'));oid=next(i for i,q in enumerate(G) if '1561003242' in q['object']);P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',18)
polys={'holdout--160':[(36,202),(44,185),(56,171),(70,158),(83,150),(96,143),(109,139),(120,146),(130,158),(137,174),(144,194),(146,210)],'holdout--83':[(64,222),(75,208),(84,193),(95,183),(106,175),(116,173),(126,165),(137,171),(147,185),(153,202),(159,225)],'holdout-121':[(105,258),(112,246),(122,235),(132,225),(144,218),(155,214),(164,222),(172,235),(181,250),(184,260)]}
import sys
variant=sys.argv[1] if len(sys.argv)>1 else 'arch';assert variant in ['arch','podium']
rows=[];proof=Image.new('RGB',(1350,3*340),'#222');dr=ImageDraw.Draw(proof)
# Original target only: independent reserve silhouette projection created
# before actual render. Read exact binary raster IDs if podium.
if variant=='podium':fi=open(audit/'base-1065-output-private.bin','rb')
for i,q in enumerate(V):
 k=q['name'];I=Image.open(src/(k+'-private.png')).convert('RGB');A=Image.open(d/(k+'-base-oidn.png')).convert('RGB');B=Image.open(d/(k+'-'+variant+'-oidn.png')).convert('RGB');W,H=A.size
 ref=np.asarray(I.resize((W,H),Image.Resampling.LANCZOS),dtype='f4')/255.;a=np.asarray(A,dtype='f4')/255.;b=np.asarray(B,dtype='f4')/255.;ea=np.abs(a-ref).mean(-1);eb=np.abs(b-ref).mean(-1)
 if variant=='arch':
  mask=Image.new('L',(W,H));ImageDraw.Draw(mask).polygon(polys[k],fill=255);m=np.asarray(mask)>0;masks={'fixedCrown':m}
  xy=np.array(polys[k]);lo=xy.min(0)-18;hi=xy.max(0)+18;crop=(*lo,*hi)
 else:
  ID=np.frombuffer(fi.read(W*H*4),np.int32).reshape(H,W);dep=np.frombuffer(fi.read(W*H*4),np.float32).reshape(H,W)
  yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/q['F'],(yy+.5-H/2)/q['F'],np.ones_like(xx)],-1)@np.asarray(q['R']);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);cam=min(P,key=lambda s:np.linalg.norm(np.array(s['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(cam['cameraLocalM'])-q['C'])<.1;rays=rays@np.asarray(cam['rotationCameraToWorld']);u=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/holdout')/(cam['id']+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw]
  sky=minimum_filter((L0==10).astype('u1'),size=5)>0;build=minimum_filter((L0==2).astype('u1'),size=3)>0;m=ID==oid;masks={'fixedOriginalSky':m&sky,'fixedOriginalBuilding':m&build,'fixedStaticUnion':m&(sky|build)};y,x=np.where(m);crop=(int(x.min()-16),int(y.min()-20),int(x.max()+16),int(y.max()+20))
 row={'case':k,'baseWholeMAE':float(ea.mean()),'candidateWholeMAE':float(eb.mean())}
 for name,m in masks.items():
  n=int(m.sum());row[name]={'pixels':n,'baseMAE':float(ea[m].mean()) if n else None,'candidateMAE':float(eb[m].mean()) if n else None}
 rows.append(row)
 for j,im in enumerate([I,A,B]):
  im=im.crop(crop);scale=min(440/im.width,308/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS);proof.paste(im,(450*j,i*340));dr.text((j*450+4,i*340+312),k+' | '+['actual photo','prior 1051',variant+' candidate'][j],font=font,fill='white')
proof.save(d/(variant+'-1069-comparison-private.jpg'),quality=94)
rep={'variant':variant,'rows':rows,'limits':'Actual independent matched source-camera renders; ROI masks fixed from reserved source contour or prespecified original exported object projection and source semantic labels. Dynamic lighting/low native detail limits exact color evaluation. Shape/texture candidate not selected merely by metric.'}
(d/(variant+'-1069-evaluation-public.json')).write_text(json.dumps(rep,indent=2));print(rep)
