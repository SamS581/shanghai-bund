"""Focused native feature registration for actual steps that are mostly
occluded in whole-route stereo. Training cameras only; hand-marked static
surface polygons, reciprocal SIFT correspondences, known calibrated poses,
multi-camera tracks and robust positive-depth triangulation."""
import json,numpy as np,cv2,itertools
from pathlib import Path
from collections import defaultdict
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
cv2.setNumThreads(1);p=Path('quality-pilot-387/stairs-profile-564')
C={q['label'].split('-train')[0]:q for q in json.load(open(p/'cases-private.json'))}
# Strict polygons deliberately avoid most foreground people. Upper pier and
# steel cap are static context, while tread polygons target the exposed gray steps.
polys={
'-55.91': [[(450,850),(706,754),(750,751),(752,864),(700,875),(680,934),(610,976),(453,981)],[(450,886),(700,856),(700,945),(665,960),(450,980)]],
'-58.63': [[(730,789),(925,724),(968,725),(968,825),(921,850),(943,890),(866,899),(835,877),(805,839),(730,856)],[(822,842),(904,818),(937,832),(951,883),(925,895),(869,895),(845,873)]],
'-61.62': [[(970,772),(1145,725),(1213,724),(1210,833),(1170,837),(1232,873),(1200,891),(1135,868),(1082,837),(973,845)],[(1010,838),(1117,824),(1145,842),(1180,872),(1152,881),(1080,843)]],
'-64.21': [[(1080,785),(1289,698),(1350,703),(1347,793),(1281,797),(1257,814),(1200,794),(1120,815),(1080,825)]]
}
keys=list(polys);F={};D={};RAYS={};sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.012,edgeThreshold=12,sigma=1.2)
for k in keys:
 im=cv2.imread(str(p/(k+'-train.jpg')));mask=np.zeros(im.shape[:2],np.uint8)
 for poly in polys[k]:cv2.fillPoly(mask,[np.array(poly,np.int32)],255)
 # avoid feature descriptor support spilling into moving people.
 mask=cv2.erode(mask,np.ones((7,7),np.uint8))
 kp,des=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);xy=np.array([x.pt for x in kp]);F[k]=xy;D[k]=des;q=C[k];u=np.c_[(xy+.5-q['size']/2)/q['focalPx'],np.ones(len(xy))]@np.asarray(q['RworldToCamera']);u/=np.linalg.norm(u,axis=1)[:,None];RAYS[k]=u
 print(k,len(xy),flush=True)
def tri(t):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,j in t:
  r=RAYS[k][j];N=np.eye(3)-np.outer(r,r);A+=N;b+=N@C[k]['C']
 try:P=np.linalg.solve(A,b)
 except np.linalg.LinAlgError:return None,None
 es=[]
 for k,j in t:
  q=C[k];v=(P-np.asarray(q['C']))@np.asarray(q['RworldToCamera']).T
  if v[2]<=0:return None,None
  uv=v[:2]/v[2]*q['focalPx']+q['size']/2-.5;es.append(float(np.linalg.norm(uv-F[k][j])))
 return P,np.array(es)
parent={};members={}
def rt(x):
 if x not in parent:parent[x]=x;members[x]={x}
 if parent[x]!=x:parent[x]=rt(parent[x])
 return parent[x]
edges=[];bf=cv2.BFMatcher(cv2.NORM_L2)
for a,b in itertools.combinations(keys,2):
 if D[a] is None or D[b] is None:continue
 fw=bf.knnMatch(D[a],D[b],k=2);bw=bf.knnMatch(D[b],D[a],k=2)
 back={q[0].queryIdx:q[0].trainIdx for q in bw if len(q)==2 and q[0].distance<.85*q[1].distance}
 n=0
 for q in fw:
  if len(q)!=2:continue
  v,w=q
  if v.distance>=.85*w.distance or back.get(v.trainIdx)!=v.queryIdx:continue
  x=(a,v.queryIdx);y=(b,v.trainIdx);P,e=tri([x,y])
  if P is None or max(e)>2.5 or not (7.0<P[0]<13.8 and -66<P[2]<-54 and -4.8<P[1]<.2):continue
  d=np.degrees(np.arccos(np.clip(RAYS[a][x[1]]@RAYS[b][y[1]],-1,1)))
  if d<3:continue
  n+=1;edges.append((v.distance/w.distance+max(e)/10,x,y))
 print(a,b,n,flush=True)
for score,x,y in sorted(edges):
 a,b=rt(x),rt(y)
 if a==b:continue
 group=members[a]|members[b]
 if len({k for k,j in group})!=len(group):continue
 P,e=tri(list(group))
 if P is None or max(e)>3.:continue
 parent[b]=a;members[a]=group;del members[b]
rows=[]
for group in members.values():
 if len(group)<2:continue
 P,e=tri(list(group))
 if P is None or max(e)>3:continue
 rows.append({'P':P.tolist(),'views':len(group),'residual':e.tolist(),'tracks':{k:F[k][j].tolist() for k,j in group}})
(p/'stair-native-tracks-private.json').write_text(json.dumps(rows,indent=2))
n3=sum(r['views']>=3 for r in rows)
report={'trainingViews':len(keys),'reciprocalGeometricMatches':len(edges),'triangulatedTracks':len(rows),'threeOrMoreViews':n3,'medianReprojectionPx':float(np.median([v for r in rows for v in r['residual']])) if rows else None,'limits':'Static hand-marked training regions with 2- or 3+ view feature triangulation. Further step profile fitting and independent photo checks required.'};(p/'stair-native-tracks-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
for k in keys:
 im=Image.open(p/(k+'-train.jpg'));d=ImageDraw.Draw(im)
 for r in rows:
  if k not in r['tracks']:continue
  x,y=r['tracks'][k];col='lime' if r['views']>=3 else 'yellow';d.ellipse((x-3,y-3,x+3,y+3),outline=col,width=2)
 for poly in polys[k]:d.line(poly+[poly[0]],fill='cyan',width=2)
 im.thumbnail((1000,1000));im.save(p/(k+'-native-tracks-private.jpg'),quality=91)
