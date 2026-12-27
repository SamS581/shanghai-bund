"""Training-only candidate positions of warm luminous fixtures in existing west-shore context.
Small bright connected components matched by calibrated rays, no night photometry claim.
"""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-roadside-light-tracks-1922';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};train=[60,63,65,67,71,73,75,77,79,81,83,86,88];assert all(cams[i]['role']=='training'for i in train)
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def ray(i,p):
 C,f,r,u,q=frame(i);d=f+(p[...,0,None]-(q['W']-1)/2)*r/q['F']-(p[...,1,None]-(q['H']-1)/2)*u/q['F'];return d/np.linalg.norm(d,axis=-1,keepdims=True)
def proj(i,X):
 C,f,r,u,q=frame(i);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1)
points={};rays={};sizes={}
for i in train:
 img=Image.open(A/f'{i}-source-private.png').convert('RGB');a=np.asarray(img,float)/255;r,g,b=a.transpose(2,0,1);mask=(r>.89)&(g>.65)&(b<.68)&(r-b>.25)&(r>=g*.98);mask[:250]=False;mask[625:]=False;mask[:,:510]=False
 # Morphologically preserve discrete cores, remove one-pixel speckles.
 N,l,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8);ps=[];sz=[];d=ImageDraw.Draw(img)
 for k in range(1,N):
  x,y,w,h,area=stats[k]
  if not(3<=area<=220 and w<=28 and h<=28):continue
  p=cent[k];ps.append(p.tolist());sz.append(int(area));d.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),outline='#00ffff',width=2)
 if ps:points[i]=np.asarray(ps);rays[i]=ray(i,points[i]);sizes[i]=sz
 img.save(O/f'{i}-candidates-private.jpg',quality=87);print(i,len(ps),flush=True)
Cs={i:frame(i)[0]for i in points}
def tri(ns):
 cs=np.array([Cs[i]for i,k in ns]);ds=np.array([rays[i][k]for i,k in ns]);A=np.eye(3)[None]-ds[:,:,None]*ds[:,None,:];x=np.linalg.lstsq(A.sum(0),(A@cs[:,:,None]).sum(0).ravel(),rcond=None)[0];err=np.array([np.linalg.norm(proj(i,x)-points[i][k])for i,k in ns]);dep=np.sum((x-cs)*ds,axis=1);return x,err,dep
# Bounds are general vicinity and approximate source lamp heights; final actual scene support check required.
def allowed(x):
 return 175<x[0]<330 and 535<x[2]<785 and -1.5<x[1]<12
edges=[]
for a,i in enumerate(points):
 for j in list(points)[a+1:]:
  if np.linalg.norm(Cs[i]-Cs[j])<6:continue
  for k in range(len(points[i])):
   for l in range(len(points[j])):
    ns=[(i,k),(j,l)];x,e,d=tri(ns)
    if allowed(x) and d.min()>7 and e.max()<2.3:
     # Seek corroboration in a third frame before including a pair.
     support=[]
     for m in points:
      if m in (i,j):continue
      distances=np.linalg.norm(points[m]-proj(m,x),axis=1)
      j0=int(np.argmin(distances))
      if distances[j0]<3.2:support.append((m,j0))
     if support:edges.append((len(support),float(e.max()),ns+support))
edges.sort(key=lambda z:(-z[0],z[1]));used=set();tracks=[]
for _,_,ns in edges:
 ns=[x for x in ns if x not in used]
 if len(ns)<3 or len(set(i for i,k in ns))<3:continue
 x,e,d=tri(ns)
 if not allowed(x) or d.min()<7:continue
 good=[q for q,ee in zip(ns,e)if ee<3.0]
 if len(good)<3:continue
 x,e,d=tri(good);span=max(np.linalg.norm(Cs[i]-Cs[j])for i,k in good for j,l in good)
 if span<10 or e.max()>3.2 or np.median(e)>1.8 or not allowed(x)or d.min()<7:continue
 if any(np.linalg.norm(x-np.array(q['XYZ']))<1.2 for q in tracks):continue
 tracks.append({'XYZ':x.tolist(),'views':len(good),'spanM':float(span),'medianReprojectionPx':float(np.median(e)),'maxReprojectionPx':float(e.max()),'trainingMarks':{str(i):points[i][k].tolist()for i,k in good}})
 used.update(good)
report={'limits':'Small warm bright cores in source dusk images, multi-view geometric matches, still candidate luminous positions; could be reflections or illuminated foliage. No absolute lumens or nighttime source fitting. Audit actual road fixtures and source marks before placement.','trainingRows':train,'candidateCounts':{str(i):len(points.get(i,[]))for i in train},'tracks':tracks}
(O/'roadside-light-tracks-public.json').write_text(json.dumps(report,indent=2));print('tracks',len(tracks));print(json.dumps(tracks,indent=2))
