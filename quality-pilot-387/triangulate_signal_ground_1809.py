"""Triangulate static pavement feature correspondences from overlapping native top-down crops.
Training-only multi-camera tracks, with physical geometry gating and same-camera duplicate rejection.
"""
from pathlib import Path
import json,cv2,numpy as np
from scipy.ndimage import map_coordinates
from scipy.interpolate import LinearNDInterpolator
from itertools import combinations
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-deck-native-ground-1808';g=np.load(O/'selected-deck-grid-private.npz');V=g['V'];wd=g['width'];z=V[:,0,2];d=np.load(O/'ground-height-sweep-private.npz');D=d['delta'];Z=d['Z'];U=d['U'];cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=cal['C'];train=[71,73,74,75,76,77,81,83,84,86];terrain=LinearNDInterpolator(V[:,:,[0,2]].reshape(-1,2),V[:,:,1].ravel(),fill_value=np.nan);cv2.setNumThreads(2)
feat={};sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.009,edgeThreshold=10)
for i in train:
 im=cv2.imread(str(O/f'ortho{i}-private.png'),cv2.IMREAD_UNCHANGED);mask=cv2.erode(np.uint8(im[:,:,3]>240)*255,np.ones((7,7),np.uint8));gray=cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2GRAY);mask[(gray<48)|(gray>212)]=0;kp,des=sift.detectAndCompute(gray,mask);uv=np.array([q.pt for q in kp]);meta=json.load(open(O/f'ortho{i}-coordinates-public.json'));Z2=meta['zRange'][0]+(uv[:,0]/899)*np.diff(meta['zRange'])[0];U2=meta['uRange'][0]+(uv[:,1]/899)*np.diff(meta['uRange'])[0];idx=np.interp(Z2,z,np.arange(len(z)));tx=24*U2/np.interp(Z2,z,wd);P=np.stack([map_coordinates(V[:,:,k],(idx,tx),order=1,mode='nearest')for k in range(3)],-1);P[:,1]+=map_coordinates(D,(np.interp(U2,U,np.arange(len(U))),np.interp(Z2,Z,np.arange(len(Z)))),order=1,mode='nearest');ray=P-C[i];ray/=np.linalg.norm(ray,axis=1)[:,None];feat[i]=(uv,des,P,ray);print(i,len(uv),flush=True)
def tri(nodes):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,k in nodes:
  r=feat[i][3][k];m=np.eye(3)-np.outer(r,r);A+=m;b+=m@C[i]
 try:P=np.linalg.solve(A,b)
 except np.linalg.LinAlgError:return None
 y=float(terrain(P[[0,2]])[0])
 if not np.isfinite(y) or abs(P[1]-y)>.90:return None
 errs=[]
 for i,k in nodes:
  r=feat[i][3][k];q=P-C[i];q/=np.linalg.norm(q);errs.append(np.arccos(np.clip(q@r,-1,1))*1220.)
 if max(errs)>4.5:return None
 return P,np.array(errs),y
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[];pairCount={}
for i,j in combinations(train,2):
 if np.linalg.norm(C[i]-C[j])>10:continue
 a,b=feat[i][1],feat[j][1];m=bf.knnMatch(a,b,k=8);n=bf.knnMatch(b,a,k=8)
 def choose(cands,i,j):
  out={}
  for cand in cands:
   good=[]
   for x in cand:
    if x.distance>260:continue
    if np.linalg.norm(feat[i][2][x.queryIdx]-feat[j][2][x.trainIdx])>1.2:continue
    if tri([(i,x.queryIdx),(j,x.trainIdx)])is not None:good.append(x)
   if not good:continue
   x=good[0]
   if len(good)>1 and x.distance>=.83*good[1].distance:continue
   if len(good)==1 and x.distance>200:continue
   out[x.queryIdx]=(x.trainIdx,float(x.distance/(good[1].distance+1e-12))if len(good)>1 else .8)
  return out
 fw=choose(m,i,j);rv=choose(n,j,i);count=0
 for k,(l,s)in fw.items():
  if rv.get(l,(-1,))[0]!=k:continue
  edges.append((s,[(i,k),(j,l)]));count+=1
 pairCount[f'{i}-{j}']=count;print('pair',i,j,count,flush=True)
parent={};groups={}
def root(n):
 if n not in parent:parent[n]=n;groups[n]={n}
 while parent[n]!=n:n=parent[n]
 return n
for score,nodes in sorted(edges):
 a,b=map(root,nodes)
 if a==b:continue
 g=groups[a]|groups[b]
 if len(set(i for i,k in g))!=len(g)or tri(g)is None:continue
 parent[b]=a;groups[a]=g;del groups[b]
records=[]
for g in groups.values():
 if len(g)<2:continue
 q=tri(g)
 if q is None:continue
 p,e,y=q;records.append({'worldXYZ':p.tolist(),'heightResidualM':float(p[1]-y),'observationCount':len(g),'medianReprojectionPxNative':float(np.median(e)),'baselineM':float(max(np.linalg.norm(C[i]-C[j])for(i,k),(j,l)in combinations(g,2))),'rows':[i for i,k in sorted(g)]})
P=np.array([q['worldXYZ']for q in records]);H=np.array([q['heightResidualM']for q in records]);N=np.array([q['observationCount']for q in records]);B=np.array([q['baselineM']for q in records]);reliable=(N>=3)&(B>=3.5);np.savez_compressed(O/'ground-triangulated-private.npz',xyz=P,residual=H,support=N,baseline=B)
out={'limits':'Training-only triangulation on native projected pavement features, bounded to the old physical deck. Repetitive grout and moving people are potential outliers. Three-camera long-baseline subset more reliable; no change to geometry selected.','trainingRows':train,'pairCounts':pairCount,'tracks':len(records),'threeViewLongBaselineTracks':int(reliable.sum()),'medianHeightResidualM':float(np.median(H[reliable]))if reliable.any()else None,'heightResidualPercentilesM':np.percentile(H[reliable],[5,25,50,75,95]).tolist()if reliable.any()else None,'records':records}
(O/'ground-triangulated-public.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='records'},flush=True)
