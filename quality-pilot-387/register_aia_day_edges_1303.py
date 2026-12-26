"""Calibrate recent AIA road views against fixed mapped tower geometry.
Use manual architectural silhouette controls at 1024x768 projection, upper 400px diagnostic crop,
and reserve other rows. No colors of the whole-photo reserve enter fitting."""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-day-1294'
Q={q['id']:q for q in json.load(open(d/'projection-views-1301-private.json'))}
G=json.load(open(p/'lot91-1227/intermediate-tower-1260-private.json'));V=np.asarray(G['footprint']);top=G['roofY'];W,H=1024,768
# x edges visible before foreground Raffles podium blocks the west side.
# Row coordinates correspond to top 400 rows of the 1024x768 audit image, NOT a resized 400px image.
O={
'2945957902423397':{'fit':[(136,378,449),(159,378,450),(175,378,450)],'check':[(145,378,450),(187,378,451)],'roof':114},
'1917787306060604':{'fit':[(92,358,448),(113,358,450),(137,358,451)],'check':[(103,358,449),(151,359,451)],'roof':70},
'1021388286913627':{'fit':[(45,298,413),(77,299,414),(111,299,415)],'check':[(62,298,414),(134,300,415)],'roof':16},
'4223610651105301':{'fit':[(24,225,371),(48,225,372),(75,226,372)],'check':[(37,225,371),(90,226,372)],'roof':None}}
def cam(q,a):
 R=Rotation.from_euler('xyz',a[:3],degrees=True).as_matrix()@np.array(q['R']);C=np.array(q['cameraWorldM'])+a[3:6];f,k1,k2=q['cameraParameters'];return C,R,f*(1+a[6]),k1,k2
def proj(q,P,a):
 C,R,f,k1,k2=cam(q,a);Z=(P-C)@R.T;uv=Z[...,:2]/np.maximum(Z[...,2,None],1e-5);r=(uv*uv).sum(-1);uv*=1+(k1*r+k2*r*r)[...,None];uv=uv*f*W+[W/2,H/2];return uv
lev=np.linspace(-3.4,top,120);P=np.stack(np.broadcast_arrays(V[:,0,None],lev[None,:],V[:,1,None]),-1)
def edge(q,y,a):
 uv=proj(q,P,a);xs=[]
 for z in uv:
  ix=np.argsort(z[:,1]);by=z[ix,1]
  if by.min()<=y<=by.max():xs.append(np.interp(y,by,z[ix,0]))
 if len(xs)<2:return np.array([9999.,9999.])
 return np.array([min(xs),max(xs)])
def roof(q,a):return proj(q,P[:,-1,:],a)[:,1].min()
rows=[];proof=Image.new('RGB',(1024,420*len(O)),'#222')
for i,(id,o) in enumerate(O.items()):
 q=Q[id]
 def err(keys,a):return np.concatenate([edge(q,y,a)-[l,r] for y,l,r in keys])
 def residual(a):
  e=err(o['fit'],a)
  if o['roof'] is not None:e=np.r_[e,(roof(q,a)-o['roof'])*1.25]
  return np.r_[e,a[:3]*1.8,a[3:6]*.38,a[6]*95]
 init=np.zeros(7);opt=least_squares(residual,init,bounds=([-7,-6,-4,-12,-1.3,-12,-.10],[7,6,4,12,1.3,12,.10]),loss='soft_l1',f_scale=3,max_nfev=550);a=opt.x
 C,R,f,k1,k2=cam(q,a);ferr=np.abs(err(o['fit'],a));ce=np.abs(err(o['check'],a));old=np.abs(err(o['check'],init));re=None if o['roof'] is None else abs(roof(q,a)-o['roof'])
 accepted=bool(np.median(ce)<6 and np.median(ferr)<5 and (re is None or re<12))
 row={'id':id,'role':q['role'],'cameraWorldM':C.tolist(),'R':R.tolist(),'cameraParameters':[f,k1,k2],'adjustment':a.tolist(),'fitMedianPx':float(np.median(ferr)),'checkRawMedianPx':float(np.median(old)),'checkRegisteredMedianPx':float(np.median(ce)),'checkErrorsPx':ce.tolist(),'roofResidualAuditPx':re,'accepted':accepted}
 rows.append(row);print(id,q['role'],row['fitMedianPx'],row['checkRawMedianPx'],row['checkRegisteredMedianPx'],re,accepted,flush=True)
 im=Image.open(d/(id+'.jpg')).convert('RGB').resize((1024,768)).crop((0,0,1024,400));g=ImageDraw.Draw(im)
 uv=proj(q,P,a)
 for z in uv:g.line([tuple(x) for x in z],fill='lime',width=1)
 g.line([tuple(x) for x in np.r_[uv[:,-1],uv[:1,-1]]],fill='lime',width=2)
 for y,l,r in o['fit']:
  for x in [l,r]:g.ellipse((x-3,y-3,x+3,y+3),fill='white')
 for y,l,r in o['check']:
  for x in [l,r]:g.ellipse((x-4,y-4,x+4,y+4),outline='orange',width=2)
 proof.paste(im,(0,420*i));ImageDraw.Draw(proof).text((4,420*i+402),f"{id} {q['role']} | reserved edge {np.median(old):.2f} -> {np.median(ce):.2f}px | accepted={accepted}",fill='white')
(d/'registration-1303-private.json').write_text(json.dumps(rows,indent=2));(d/'registration-1303-public.json').write_text(json.dumps({'rows':[{k:v for k,v in q.items() if k not in ['R','cameraWorldM','cameraParameters']} for q in rows],'limits':'Fixed mapped physical tower; diagnostic upper 400-row diagnostic crop from 1024x768 projection (no y scale), bounded road camera height; reserved silhouette rows. Whole-photo appearance reserve not used for any sampling. Source glare and geometry incompleteness remain.'},indent=2));proof.save(d/'registration-1303-proof-private.jpg',quality=94)
