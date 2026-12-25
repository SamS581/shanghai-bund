"""Feature-based independent training-view triangulation of lower street.
Manual broad road-strip regions bypass inaccurate far semantic labels; match
RootSIFT with geometric epipolar constraints, mutually consistent tracks,
positive depth, and robust reprojection checks. Dynamic objects should not
survive >=3-view geometry; inspect resulting support before treating as road.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387/central-road-718');out=Path('quality-pilot-387/central-road-727');out.mkdir(exist_ok=True);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
poly={
 -10:[(300,669),(1400,750),(1400,827),(300,761)],
 15:[(350,677),(1400,735),(1400,817),(350,748)],
 40:[(50,679),(1400,708),(1400,798),(50,742)],
 60:[(0,688),(1439,697),(1439,799),(0,771)],
 80:[(20,702),(1400,667),(1400,737),(20,790)],
 100:[(140,721),(1400,663),(1400,730),(140,793)],
 120:[(10,741),(1439,654),(1439,703),(10,820)],
 140:[(10,742),(1439,656),(1439,700),(10,819)]}
S={};sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.006,edgeThreshold=15,sigma=1.1)
for k,points in poly.items():
 im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'));mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(points,'i4')],255);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);kp,des=sift.detectAndCompute(gray,mask);uv=np.array([x.pt for x in kp]);des=np.sqrt(des/np.maximum(des.sum(1,keepdims=True),1e-6)).astype('f4');q=M[k];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);K=q['intrinsicsNormalized'];A=np.stack([(uv[:,0]/1440-K[2])/K[0],(uv[:,1]/1440-K[3])/K[1],np.ones(len(uv))],-1)@R;A/=np.linalg.norm(A,axis=1,keepdims=True);S[k]={'uv':uv,'des':des,'rays':A,'C':C,'R':R,'K':K};print(k,len(uv),flush=True)
def project(X,k):
 q=S[k];v=(X-q['C'])@q['R'].T;K=q['K'];uv=(v[...,:2]/v[...,2:]*K[:2]+K[2:])*1440;return uv,v[...,2]
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,i in obs:
  r=S[k]['rays'][i];m=np.eye(3)-np.outer(r,r);A+=m;b+=m@S[k]['C']
 try:return np.linalg.solve(A,b)
 except np.linalg.LinAlgError:return None
bf=cv2.BFMatcher();edges=[]
keys=list(S)
for j,ka in enumerate(keys):
 a=S[ka]
 for kb in keys[j+1:]:
  if kb-ka>85:continue
  b=S[kb];p1=bf.knnMatch(a['des'],b['des'],k=2);p2=bf.knnMatch(b['des'],a['des'],k=2);back={m.queryIdx:m.trainIdx for m,n in p2 if m.distance<n.distance*.80}
  count=0
  for m,n in p1:
   if m.distance>=n.distance*.80 or back.get(m.trainIdx)!=m.queryIdx:continue
   ia,ib=m.queryIdx,m.trainIdx;obs=[(ka,ia),(kb,ib)];X=tri(obs)
   if X is None:continue
   if not(-65<X[0]<7 and -9<X[1]<1 and -42<X[2]<155):continue
   ua,da=project(X,ka);ub,db=project(X,kb)
   if min(da,db)<6 or max(da,db)>120:continue
   err=max(np.linalg.norm(ua-a['uv'][ia]),np.linalg.norm(ub-b['uv'][ib]))
   if err>2.5:continue
   edges.append((m.distance,obs[0],obs[1]));count+=1
  if count:print('pair',ka,kb,count,flush=True)
# deterministic merge with at most one point per camera, then reject tracks
# failing full 3-view reprojection. No forced completion.
parent={};members={}
def find(x):
 if x not in parent:parent[x]=x;members[x]={x[0]:x[1]}
 if parent[x]!=x:parent[x]=find(parent[x])
 return parent[x]
for _,a,b in sorted(edges):
 A=find(a);B=find(b)
 if A==B:continue
 if set(members[A])&set(members[B]):continue
 parent[B]=A;members[A].update(members.pop(B))
tracks=[]
for root,obs in members.items():
 if len(obs)<3:continue
 pairs=list(obs.items());X=tri(pairs)
 if X is None:continue
 err=[];depth=[]
 for k,i in pairs:
  uv,z=project(X,k);err.append(float(np.linalg.norm(uv-S[k]['uv'][i])));depth.append(float(z))
 if max(err)>3.0 or min(depth)<6:continue
 # split off upper fixtures; examine longitudinal plane support later.
 if not(-65<X[0]<7 and -9<X[1]<1 and -42<X[2]<155):continue
 tracks.append({'worldM':X.tolist(),'reprojectionMedianPx':float(np.median(err)),'reprojectionMaxPx':max(err),'observations':[{'station':k,'uv':S[k]['uv'][i].tolist()} for k,i in pairs]})
(out/'tracks-727-private.json').write_text(json.dumps(tracks,indent=2));X=np.array([q['worldM'] for q in tracks]);print('tracks',len(tracks),'bbox',X.min(0).tolist() if len(X) else None,X.max(0).tolist() if len(X) else None,flush=True)
# visualize sample support in source crops to detect cars, poles and shrubs.
imout=Image.new('RGB',(1440,640),'#222');d=ImageDraw.Draw(imout)
for j,k in enumerate([15,40,60,80]):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 for tr in tracks:
  o=next((q for q in tr['observations'] if q['station']==k),None)
  if o:
   u,v=o['uv'];dr.ellipse((u-3,v-3,u+3,v+3),outline='lime',width=2)
 im=im.crop((0,650,1440,800)).resize((1440,150));imout.paste(im,(0,j*160+10));d.text((5,j*160),str(k),fill='white')
imout.save(out/'tracks-727-overlay-private.jpg',quality=94)
# report only source/geometry counts, not exact locations.
rep={'calibratedTrainingViews':len(S),'mutuallyMatchedPairEdges':len(edges),'tracksAtLeast3Views':len(tracks),'medianReprojectionPx':float(np.median([q['reprojectionMedianPx'] for q in tracks])) if tracks else None,'lowerStreetDepthCandidates':int((X[:,1]<-3).sum()) if len(X) else 0,'limits':'Broad manually delimited static-strip region; tracks can include trees, fixtures and curb. Must visually identify ground before selecting road elevation.'};(out/'tracks-727-public.json').write_text(json.dumps(rep,indent=2));print(rep)
