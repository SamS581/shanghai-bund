"""Explore metric lower-road plane from manually delimited *static* training
crosswalk fragments. The panorama semantic labels miss these distant stripes.
Sweep physical height; use actual calibrated source crops and pairwise
projective gradients. Cross-view agreement is diagnostic, not proof of a
complete pavement scan. No held-out pixels are used.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/central-road-718');out=Path('quality-pilot-387/central-road-725');out.mkdir(exist_ok=True)
M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
# Manually delineate the exposed road paint/bitumen, not moving traffic.
poly={15:[[(747,727),(792,728),(795,745),(747,744)],[(809,732),(881,736),(875,750),(809,747)]],
40:[[(748,733),(811,735),(810,758),(749,753)],[(830,739),(853,742),(851,758),(830,756)],[(871,744),(903,746),(905,755),(872,754)]],
60:[[(656,750),(774,749),(773,766),(650,765)],[(875,725),(1012,728),(1010,749),(878,746)],[(880,755),(1006,754),(1006,766),(881,766)]],
80:[[(709,739),(753,741),(790,736),(804,749),(797,755),(708,755)]]}
sources=[]
for z,polys in poly.items():
 im=np.asarray(Image.open(p/f'view-{z}.jpg').convert('RGB'));mask=np.zeros(im.shape[:2],'u1')
 for P in polys:cv2.fillPoly(mask,[np.array(P,'i4')],255)
 mask=cv2.erode(mask,np.ones((3,3),'u1'))
 sources.append((z,im,mask))
 # save actual annotated source evidence; no generative artwork
 v=Image.fromarray(im);d=ImageDraw.Draw(v)
 for P in polys:d.line(P+[P[0]],fill='lime',width=2)
 v.crop((590,690,1050,800)).save(out/f'source-{z}-mask-private.jpg',quality=92)
X,Z=np.meshgrid(np.arange(-62,-10,.10,dtype='f4'),np.arange(35,90,.10,dtype='f4'))
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];uv=(v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize']);return uv[...,0].astype('f4'),uv[...,1].astype('f4'),v[...,2]
rows=[];data={}
for y in np.arange(-6.2,-1.8+.001,.1):
 P=np.stack([X,np.ones_like(X)*y,Z],-1);I=[];V=[];G=[]
 for z,im,mask in sources:
  u,v,depth=project(P,z);m=cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0;m&=depth>0
  c=cv2.remap(im,u,v,cv2.INTER_LINEAR).astype('f4')/255
  l=c.mean(-1);blur=cv2.GaussianBlur(l,(0,0),1.2);g=l-blur
  I.append(c);V.append(m);G.append(g)
 I=np.array(I);V=np.array(V);G=np.array(G);pair=[];weighted=[];count=V.sum(0)
 for i in range(len(sources)):
  for j in range(i+1,len(sources)):
   m=V[i]&V[j];n=int(m.sum())
   if n<25:continue
   a=G[i][m];b=G[j][m];ncc=float(np.corrcoef(a,b)[0,1]) if a.std()>.001 and b.std()>.001 else 0.
   mae=float(abs(I[i][m]-I[j][m]).mean());pair.append({'cameras':[sources[i][0],sources[j][0]],'overlapM2':n*.01,'gradientCorrelation':ncc,'colorMAE':mae});weighted.append((n,ncc,mae))
 if weighted:
  w=np.array(weighted);corr=float(np.average(w[:,1],weights=w[:,0]));mae=float(np.average(w[:,2],weights=w[:,0]))
 else:corr=-1;mae=1
 # avoid free choice of plane on disjoint views; report scores separately
 m2=count>=2;m3=count>=3;score=corr-.55*mae
 row={'heightM':float(y),'overlap2M2':float(m2.sum()*.01),'overlap3M2':float(m3.sum()*.01),'gradientCorrelation':corr,'colorMAE':mae,'score':score,'pairs':pair};rows.append(row)
 data[round(float(y),3)]=(I,V)
# Prior physical road about -3.3m. Select only overlap>=3 m² and multiple
# compatible source pairs; broad/ambiguous peaks must stay candidates.
best=sorted([r for r in rows if r['overlap2M2']>=3 and len(r['pairs'])>=2],key=lambda r:-r['score'])[:5]
(out/'sweep-725-private.json').write_text(json.dumps({'rows':rows,'rankedCandidates':best,'limits':'Manual static masks; repeated crosswalk stripes and sparse baseline may make height ambiguous. Training diagnostic only; not complete measured road or selected geometry.'},indent=2))
print('top',[(round(r['heightM'],2),round(r['overlap2M2'],1),round(r['gradientCorrelation'],3),round(r['colorMAE'],3)) for r in best],flush=True)
# Save only three small evidence views rather than a full volume.
for row in best[:3]:
 y=round(row['heightM'],3);I,V=data[y];N=V.sum(0);rgb=(I*V[...,None]).sum(0)/np.maximum(N[...,None],1);rgba=np.concatenate([rgb,(N>=2)[...,None]],-1);Image.fromarray((np.clip(rgba,0,1)*255).astype('u1'),'RGBA').save(out/f'overlap-y{y:.1f}.png')
