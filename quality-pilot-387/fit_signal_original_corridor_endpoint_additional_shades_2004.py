"""Recover candidate warm promenade lantern shade centers by multiview
triangulation. Restrict to source-grounded approximate rail vicinity and
height observed in preceding region; require several distinct training
frames and leave-one-view check. Visual classification before use."""
import json,numpy as np
from scipy.ndimage import label,center_of_mass
from scipy.spatial import cKDTree
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);D5=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));D6=json.load(open(R/'original-corridor-endpoint-context-refined-deck-private.json'));D={'stationStart':480.1,'stationEnd':D6['stationEnd']};rail=np.concatenate([np.array(D5['rail']),np.array(D6['rail'])[1:]]);st=np.r_[np.linspace(D5['stationStart'],D5['stationEnd'],len(D5['rail'])),np.linspace(D6['stationStart'],D6['stationEnd'],len(D6['rail']))[1:]];tree=cKDTree(rail[:,:2]);data=[]
for q in C:
 i=q['row'];assert q['part']=='train';im=np.array(Image.open(R/f'original-corridor-sixth-forward-{i}-train-source-private.jpg').convert('RGB'),float)/255;y,x=np.indices(im.shape[:2]);m=(im[:,:,0]>.87)&(im[:,:,1]>.78)&(im[:,:,0]-im[:,:,2]>.055)&(y>195)&(y<430)
 L,n=label(m);cnt=np.bincount(L.ravel());good=np.flatnonzero((cnt>=3)&(cnt<=2500));good=good[good!=0]
 yx=np.array(center_of_mass(m,L,good));px=yx[:,::-1];dc=np.c_[(px-np.array(q['principal']))/q['focalPx'],np.ones(len(px))]@np.asarray(q['cameraFrame'])@B.T;dc/=np.linalg.norm(dc,axis=1,keepdims=True);o=B@np.array(q['cameraLocalM']);data.append((q,o,px,dc,cKDTree(px)))
def proj(w,q,o):
 v=(w-o)@B@np.asarray(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:2]/v[2],v[2]
def support(w,tol=4.5):
 out=[]
 for j,(q,o,px,d,kd)in enumerate(data):
  uv,z=proj(w,q,o)
  if z<2.8 or z>48:continue
  dist,ix=kd.query(uv)
  if dist<tol:out.append((j,int(ix),float(dist)))
 return out
def fit(s):
 rr=np.array([data[j][3][k]for j,k,_ in s]);o=np.array([data[j][1]for j,k,_ in s]);A=np.eye(3)[None]-rr[:,:,None]*rr[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,o))
def gate(w,dist=3.5):
 off,k=tree.query(w[:2]);h=w[2]-rail[k,2];return off<dist and 3.65<h<4.55 and D['stationStart']+.8<st[k]<D['stationEnd']-.5
# Batch preliminary intersections and spatially deduplicate *before* expensive
# per-view association. Makes the remaining 180m tract practical on CPU.
raw=[]
for j in range(len(data)):
 for k in range(j+1,min(j+7,len(data))):
  _,a,_,da,_=data[j];_,b,_,db,_=data[k];v=b-a
  if not 3.0<np.linalg.norm(v)<18:continue
  dot=da@db.T;den=1-dot**2;av=da@v;bv=db@v;ta=(av[:,None]-dot*bv[None,:])/np.maximum(den,1e-6);tb=(dot*av[:,None]-bv[None,:])/np.maximum(den,1e-6);pa=a+ta[...,None]*da[:,None,:];pb=b+tb[...,None]*db[None,:,:];mid=(pa+pb)*.5
  ok=(den>.012)&(ta>2.8)&(tb>2.8)&(ta<45)&(tb<45)&(np.linalg.norm(pa-pb,axis=-1)<.27)
  w=mid[ok]
  if not len(w):continue
  off,idx=tree.query(w[:,:2]);h=w[:,2]-rail[idx,2];good=(off<3.6)&(h>3.6)&(h<4.6)&(st[idx]>D['stationStart']+.5)&(st[idx]<D['stationEnd']-.3)
  if good.any():raw.append(w[good])
A=np.concatenate(raw);key=np.floor(A/.20).astype(np.int32);K,ix=np.unique(key,axis=0,return_inverse=True);N=np.bincount(ix);W=np.stack([np.bincount(ix,weights=A[:,k])/N for k in range(3)],1)
assoc=[];err=[]
for j,(q,o,px,d,kd)in enumerate(data):
 v=(W-o)@B@np.asarray(q['cameraFrame']).T;uv=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/np.maximum(.001,v[:,2:]);e,ii=kd.query(uv);valid=(v[:,2]>2.8)&(v[:,2]<48)&(e<4.5);assoc.append(np.where(valid,ii,-1));err.append(e)
assoc=np.asarray(assoc);err=np.asarray(err);count=(assoc>=0).sum(0);eligible=np.flatnonzero(count>=4)
print('raw intersections',len(A),'deduplicated',len(W),'multi-view candidates',len(eligible),flush=True)
cand=[]
for i in eligible:
 ss0=[(j,int(assoc[j,i]),float(err[j,i]))for j in np.flatnonzero(assoc[:,i]>=0)]
 try:w=fit(ss0)
 except np.linalg.LinAlgError:continue
 s=support(w,3.8)
 if len(s)<3:continue
 w=fit(s);s=support(w,3.8)
 if len(s)<3 or not gate(w):continue
 e=[q[2]for q in s];loo=[]
 if np.median(e)>2.8:continue
 for t in range(len(s)):
  try:w0=fit(s[:t]+s[t+1:])
  except np.linalg.LinAlgError:loo.append(1000);continue
  jj,ii,_=s[t];q,o,px,_,_=data[jj];uv,z=proj(w0,q,o);loo.append(float(np.linalg.norm(uv-px[ii])))
 if np.median(loo)>5 or max(loo)>14:continue
 cand.append((w,s,e,loo))
out=[]
for w,s,e,l in sorted(cand,key=lambda q:(-len(q[1]),np.median(q[2]),np.median(q[3]))):
 if any(np.linalg.norm(w-np.array(q['shade']['world']))<1.6 for q in out):continue
 off,k=tree.query(w[:2]);out.append(dict(name=str(len(out)),shade=dict(world=w.tolist(),station=float(st[k]),railOffsetM=float(off),heightAboveRailGround=float(w[2]-rail[k,2]),medianPx=float(np.median(e)),maxPx=float(max(e)),rows=[data[j][0]['row']for j,_,_ in s],trainingPx=[data[j][2][i].tolist()for j,i,_ in s],leaveOneMedianPx=float(np.median(l)),leaveOneMaxPx=float(max(l)))))
out=sorted(out,key=lambda q:q['shade']['station'])
for i,q in enumerate(out):q['name']=str(i)
(R/'original-corridor-endpoint-additional-shade-candidates-private.json').write_text(json.dumps(out,indent=2));print('candidate shades',len(out),[(x['name'],round(x['shade']['station'],1),round(x['shade']['railOffsetM'],2),len(x['shade']['rows']))for x in out])
rows=[q['row']for q in C][::2];sheet=Image.new('RGB',(960,180*((len(rows)+2)//3)),'#222');draw=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 im=Image.open(R/f'original-corridor-sixth-forward-{row}-train-source-private.jpg').resize((320,160));d=ImageDraw.Draw(im)
 for q in out:
  v=q['shade'];r=v['rows']
  if row not in r:continue
  x,y=np.array(v['trainingPx'][r.index(row)])*np.array([320/1100,160/700]);d.ellipse((x-3,y-3,x+3,y+3),outline='cyan',width=1);d.text((x+3,y-10),q['name'],fill='cyan')
 sheet.paste(im,(320*(j%3),180*(j//3)+18));draw.text((320*(j%3)+4,180*(j//3)+3),str(row),fill='white')
sheet.save(R/'original-corridor-endpoint-additional-shades-training-review-private.jpg',quality=93)
