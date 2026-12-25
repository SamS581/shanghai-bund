"""Relative vegetation-class support for visual-only west-side tree band,
not recovered trunk locations. Fixed source TRAIN cameras only. Reject
positions with insufficient support; source grade is provisional."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;d=p/'endpoint-native-1044';out=p/'endpoint-surface-1052'
V=[q for q in json.load(open(d/'views-1044-private.json')) if q['role']=='train'];P=json.load(open(out/'plan-1052-private.json'))['plans'];rows=[]
for heading,sign in [('north',-1),('south',1)]:
 S=np.array(P[heading]['stationsM']);z0=S[0,0];D=abs(S[:,0]-z0);dist=np.arange(4,min(85,D[-1]),6.5);off=np.array([-9.,-7.,-5.,-3.,-1.5]) if heading=='north' else np.array([-6.,-4.5,-3.,-1.8])
 # evaluate approximate tree volumes around west boundary (three heights).
 x=np.interp(dist,D,S[:,1])[:,None]+off;z=z0+sign*dist;y=np.interp(dist,D,S[:,3])
 H=np.broadcast_to(y[:,None,None]+[3.5,5.5,7.5],(len(z),len(off),3));X=np.broadcast_to(x[...,None],H.shape);Z=np.broadcast_to(z[:,None,None],H.shape);W=np.stack([X,H,Z],-1)
 hits=np.zeros(H.shape,dtype=int);elig=np.zeros_like(hits);views=np.zeros(H.shape[:2],dtype=int)
 for q in [q for q in V if q['heading']==heading]:
  r=(W-q['C'])@np.asarray(q['R']).T;uv=r[...,:2]/np.maximum(r[...,2,None],.01)*q['F']+[700,425];u=np.rint(uv[...,0]).astype(int);v=np.rint(uv[...,1]).astype(int);ok=(r[...,2]>8)&(r[...,2]<105)&(u>=0)&(u<1400)&(v>=0)&(v<850)
  L=np.asarray(Image.open(d/(q['name']+'-labels-private.png')));lab=L[np.clip(v,0,849),np.clip(u,0,1399)]
  hits+=ok&(lab==8);elig+=ok;views+=ok.any(-1)
 score=hits.sum(-1)/np.maximum(1,elig.sum(-1));score[views<2]=0
 select=[]
 for i,dist0 in enumerate(dist):
  j=int(np.argmax(score[i]));s=float(score[i,j])
  if s<.40:continue
  select.append({'distanceM':float(dist0),'stationM':float(z[i]),'offsetFromProposedWestM':float(off[j]),'candidateCenterX':float(x[i,j]),'estimatedGroundY':float(y[i]),'relativeVegetationCoverage':s,'eligibleViews':int(views[i,j])})
 rows.append({'direction':heading,'candidates':select,'limits':'Corroborated vegetation-class on estimated volumes, not measured trees or trunk centers.'})
(out/'endpoint-tree-context-1068-public.json').write_text(json.dumps({'directions':rows,'limits':'Training-only relative vegetation evidence; actual existing physical asset analogues and approximate placements remain inferred. No source identity or exact tree survey.'},indent=2));print(rows)
