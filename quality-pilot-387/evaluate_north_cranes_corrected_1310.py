"""Independent whole-photo target regions defined by projected fixed
physical envelopes. Two newly prepared whole-photo reserves + one earlier
reserve. Compare same actual cameras; never fit geometry or colors here."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');q=p/'north-context-mapillary-1214/lot91-1227';d=p/'north-cranes-1310-actual';prev=p/'north-wide-1267-actual';fresh=q/'reserve-1267';Q={r['name']:r for fn in [q/'holdout-views-private.json',fresh/'holdout-views-private.json'] for r in json.load(open(fn))}
lot=json.load(open(q/'profile-1231-public.json'));R=json.load(open(q/'raffles-1246-private.json'));I=json.load(open(q/'intermediate-tower-1260-private.json'))
def mesh(V,top,bottom):
 V=np.array(V);return np.concatenate([np.column_stack([V[:,0],np.full(len(V),y),V[:,1]]) for y in [top,bottom]],0)
cx,cz=lot['centerXZ'];th=np.linspace(0,2*np.pi,60,endpoint=False);rad=max(lot['profileRadiiM']);V=np.stack([cx+rad*np.cos(th),cz+rad*np.sin(th)],-1)
crane=json.load(open(q/'lot91-boom-1298-public.json')); CP=np.array([r['pivotWorldM'] for r in crane['rows']]+[r['representativeBoomTipWorldM'] for r in crane['rows']]);CXZ=CP[:,[0,2]];CR=np.array([[x+dx,y+dy,z+dz] for x,y,z in CP for dx in [-3,3] for dy in [-5,15] for dz in [-3,3]]);
models={'CraneUpper':CR,'Lot91':mesh(V,lot['estimatedCoreTopY'],35),'Raffles':np.concatenate([mesh(R[k],R['topY'],50) for k in ['east','west']]),'Intermediate':mesh(I['footprint'],I['roofY'],55)}
def region(q,V,shape):
 a=(V-np.array(q['C']))@np.array(q['R']).T;h,w=shape;uv=a[:,:2]/a[:,2,None]*q['F']+[w/2,h/2]
 m=np.zeros((h,w),'u1');cv2.fillConvexPoly(m,cv2.convexHull(np.rint(uv).astype('i4')),1)
 return cv2.dilate(m,np.ones((7,7),'u1'))>0
rows=[];proof=[]
for k in ['holdout--160','holdout--195','holdout-194','walk-dusk']:
 fn=d/(k+'-combined-oidn.png')
 if not fn.exists():continue
 if k=='walk-dusk':
  Ims=[Image.open(prev/(k+'-combined-oidn.png')).convert('RGB'),Image.open(fn).convert('RGB')];labels=['previous actual walk','new combined actual walk'];row={'case':k,'limits':'walking-height comparison, no matched source'}
 else:
  isfresh=k!='holdout--160';source=(fresh if isfresh else q)/(k+'-private.png');f=prev/(k+'-combined-oidn.png');Ims=[Image.open(x).convert('RGB') for x in [source,f,fn]];labels=['whole withheld source','actual previous combined','with source-anchored cranes'];A=[np.asarray(z,'f4')/255 for z in Ims];qq=Q[k];masks={name:region(qq,V,A[0].shape[:2]) for name,V in models.items()};masks['whole']=np.ones(A[0].shape[:2],bool);masks['skylineUnion']=np.logical_or.reduce([masks[x] for x in models]);row={'case':k,'freshWideHoldout':isfresh,'regions':{}}
  for name,M in masks.items():
   if not M.any():continue
   z=[float(abs(x[M]-A[0][M]).mean()) for x in A[1:]];row['regions'][name]={'pixels':int(M.sum()),'priorMAE':z[0],'combinedMAE':z[1],'relativeImprovementPct':100*(1-z[1]/max(z[0],1e-8))}
 rows.append(row);plate=Image.new('RGB',(1500,355),'#222');dr=ImageDraw.Draw(plate)
 for i,im in enumerate(Ims):
  im.thumbnail((500,330));plate.paste(im,(i*500,0));dr.text((i*500+4,333),k+' | '+labels[i],fill='white')
 proof.append(plate)
if proof:
 out=Image.new('RGB',(1500,len(proof)*355),'#222')
 for i,im in enumerate(proof):out.paste(im,(0,i*355))
 out.save(d/'comparison-1310-private.jpg',quality=94)
(d/'evaluation-1310-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed source-only geometric models and fresh wide source reserve crop selection. Previously evaluated whole-photo reserve explicitly identified. Actual rendered frames not a claim of complete skyline realism or final experience.'},indent=2));print(rows)
