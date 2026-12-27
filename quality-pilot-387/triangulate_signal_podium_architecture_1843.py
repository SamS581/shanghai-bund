"""Training-only feature tracks on visible Guangming podium. Robust 3-camera
triangulation with prior poses and architectural scene bounds. Reject foliage or
repeated-window mismatches. No source colors from reserved views."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-guangming-podium-tracks-1843';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']};train=[59,63,67,73,77,81]
# Broad source-only manually selected visible architecture patches; occluded leaf regions excluded below.
polys={
59:[[(447,320),(594,330),(594,466),(542,505),(464,503),(451,365)],[(458,511),(535,512),(541,609),(464,633)]],
63:[[(438,299),(625,321),(623,445),(565,488),(449,482),(438,365)],[(447,514),(574,513),(571,636),(451,652)]],
67:[[(438,268),(550,285),(555,335),(510,374),(452,379),(438,311)]],
73:[[(464,275),(717,307),(746,394),(714,486),(578,514),(544,352)],[(563,530),(632,546),(624,709),(565,715)]],
77:[[(365,330),(540,270),(573,324),(532,385),(492,496),(390,516)],[(628,298),(726,318),(735,397),(689,421),(646,373)]],
81:[[(350,338),(514,295),(518,373),(495,488),(365,531)]]
}
def camera(q):
 C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['W'],q['H'],q['F']
def rays(q,xy):
 C,f,r,u,W,H,F=camera(q);v=f+(xy[...,0,None]-(W-1)/2)*r/F-(xy[...,1,None]-(H-1)/2)*u/F
 return v/np.linalg.norm(v,axis=-1,keepdims=True)
def proj(q,P):
 C,f,r,u,W,H,F=camera(q);v=P-C;z=v@f;return np.stack([(W-1)/2+F*(v@r)/z,(H-1)/2-F*(v@u)/z],-1)
def tri(nodes):
 cs=np.array([camera(cams[row])[0]for row,k in nodes]);ds=np.array([rv[row][k]for row,k in nodes]);T=np.eye(3)[None,:,:]-ds[:,:,None]*ds[:,None,:];P=np.linalg.lstsq(T.sum(0),(T@cs[:,:,None]).sum(0).ravel(),rcond=None)[0]
 er=np.array([np.linalg.norm(proj(cams[row],P)-xy[row][k])for row,k in nodes]);depth=np.sum((P-cs)*ds,axis=1);return P,er,depth
def bounded(P):return 150<P[0]<194 and 607<P[2]<651 and -4.2<P[1]<26.5
S=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.014,edgeThreshold=12);xy={};desc={};rv={};rgb={}
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'));rgb[i]=im;mask=np.zeros(im.shape[:2],np.uint8)
 for poly in polys[i]:cv2.fillPoly(mask,[np.asarray(poly,np.int32)],255)
 x=im.astype(np.int16);green=(x[:,:,1]>x[:,:,0]+3)&(x[:,:,1]>x[:,:,2]+4)&(x.mean(2)<135)
 mask[cv2.dilate(green.astype(np.uint8),np.ones((7,7),np.uint8))>0]=0
 kp,de=S.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask);xy[i]=np.array([k.pt for k in kp]);desc[i]=de;rv[i]=rays(cams[i],xy[i]);print(i,len(kp),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[];paircounts=[]
for z,i in enumerate(train):
 for j in train[z+1:]:
  if np.linalg.norm(camera(cams[i])[0]-camera(cams[j])[0])<5:continue
  ab=bf.knnMatch(desc[i],desc[j],k=2);ba=bf.knnMatch(desc[j],desc[i],k=2);back={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.78*n.distance};pairs=0
  for m,n in ab:
   if m.distance>=.78*n.distance or back.get(m.trainIdx)!=m.queryIdx:continue
   a=(i,m.queryIdx);b=(j,m.trainIdx);P,er,d=tri([a,b])
   if bounded(P) and max(er)<3.8 and min(d)>8:
    edges.append((float(max(er)),a,b));pairs+=1
  paircounts.append({'rows':[i,j],'acceptedPairs':pairs})
par={};members={}
def root(n):
 if n not in par:par[n]=n;members[n]={n}
 while par[n]!=n:n=par[n]
 return n
for _,a,b in sorted(edges):
 ra,rb=root(a),root(b)
 if ra==rb:continue
 union=members[ra]|members[rb]
 if len(set(r for r,k in union))<len(union):continue
 P,e,d=tri(sorted(union))
 if not bounded(P) or max(e)>4 or min(d)<8:continue
 par[rb]=ra;members[ra]=union;del members[rb]
tracks=[]
for ns in members.values():
 if len(ns)<3:continue
 ns=sorted(ns);P,e,d=tri(ns);cs=np.asarray([camera(cams[r])[0]for r,k in ns]);span=float(np.max(np.linalg.norm(cs[:,None]-cs[None,:],axis=2)))
 if span<10 or np.median(e)>2.0 or max(e)>4:continue
 cols=[rgb[r][round(xy[r][k,1]),round(xy[r][k,0])]for r,k in ns]
 tracks.append({'P':P.tolist(),'n':len(ns),'span':span,'reprojectionPx':e.tolist(),'observations':[(r,xy[r][k].tolist())for r,k in ns],'medianRGB':np.median(cols,axis=0).tolist()})
print('tracks',len(tracks),flush=True)
P=np.asarray([q['P']for q in tracks]);K=np.array(json.load(open(A/'podium-current-overlay-public.json'))['capXZ']);planes=[]
for k in [1,2,3]:
 start,end=K[k],K[(k+1)%len(K)];d=end-start;L=np.linalg.norm(d);e=d/L;n=np.array([e[1],-e[0]])
 t=(P[:,[0,2]]-start)@e if len(P)else np.array([]);dist=(P[:,[0,2]]-start)@n if len(P)else np.array([]);ok=(t>-1)&(t<L+1)&(np.abs(dist)<5)&(P[:,1]<23.7)
 # candidate wall planes inferred from signed distance to outer cornice; find robust mode within +/-5m
 q=dist[ok];height=P[:,1][ok];bins=np.arange(-5,5.01,.25);hist,bin_edges=np.histogram(q,bins)
 peak=float((bin_edges[np.argmax(hist)]+bin_edges[np.argmax(hist)+1])/2)if len(q)else None
 sel=ok&(np.abs(dist-peak)<.60)if peak is not None else ok;v=dist[sel]
 planes.append({'edge':k,'nXZ':n.tolist(),'candidatePoints':int(ok.sum()),'modeOffsetM':peak,'modeSupport':int(sel.sum()),'medianModeOffsetM':float(np.median(v))if len(v)else None,'medianAbsDevM':float(np.median(abs(v-np.median(v))))if len(v)else None,'lowerUpperYBounds':np.percentile(P[sel,1],[5,95]).tolist()if sel.any()else None,'histogram':hist.tolist(),'binEdgesM':bin_edges.tolist()})
(O/'podium-track-private.json').write_text(json.dumps(tracks,indent=2));np.savez_compressed(O/'podium-track-points-private.npz',P=P)
(O/'podium-track-public.json').write_text(json.dumps({'limits':'Training-only approximate static feature tracks with strict match/reprojection/scene bounds. Some repeated-window or tree occlusion tracks may remain. Plane offsets are constrained hypotheses, not survey.','trainingRows':train,'paircounts':paircounts,'tracks':len(tracks),'medianTrackReprojectionPx':float(np.median([np.median(q['reprojectionPx'])for q in tracks]))if tracks else None,'planes':planes},indent=2));print(json.dumps(planes,indent=2))
