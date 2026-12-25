"""Recover two distant west roof apexes from actual continuous source-only
camera sequence; use robust sky-boundary line intersections, withheld
camera controls, and independent official OSM footprint diagnostics."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
from scipy.optimize import least_squares
from matplotlib.path import Path as PolyPath
d=Path('quality-pilot-387/west-far-towers-937')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
osm=json.load(open(d/'osm-context-937-public.json'));nodes={q['id']:q for q in osm['elements'] if q['type']=='node'}
buildings=[]
for q in osm['elements']:
 if q['type']!='way' or 'building' not in q.get('tags',{}):continue
 P=np.array([[(nodes[i]['lon']-121.48613468143118)*95183.2,(31.239699856274573-nodes[i]['lat'])*111324.7] for i in q['nodes']]);buildings.append((q,P))
def project(k,X):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
def ray(k,u):
 q=M[k];v=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(u)-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def line(P):
 a=np.polyfit(P[:,0],P[:,1],1);return least_squares(lambda l:np.polyval(l,P[:,0])-P[:,1],a,loss='soft_l1',f_scale=1.2).x
rows={}
for name,K,reserve in [('gold',[235,238,241,244,249,253,256,259,262,268,272,275],[244,259,275]),('green',[249,253,256,259,262,268,272,275,280,285],[256,272,285])]:
 prior={int(k):np.array(v) for k,v in json.load(open(d/f'{name}-predicted-938-private.json')).items()};obs={};edges={}
 for k in K:
  im=np.asarray(Image.open(d/f'view-{k}.jpg').convert('RGB')).astype('f4');x,y=np.rint(prior[k]).astype(int);sky=np.median(im[y-28:y-14,x-24:x+24],axis=(0,1))
  P=[]
  for u in range(x-30,x+38):
   sl=im[y-12:y+55,u];diff=np.linalg.norm(sl-sky,axis=1);idx=np.flatnonzero(diff>65)
   # A real roof is a broad dark surface below the sky, not a tiny isolated finial.
   valid=[a for a in idx if a+4<len(diff) and np.mean(diff[a:a+5]>65)>.8]
   if valid:P.append((u,valid[0]+y-12))
  P=np.asarray(P);left=P[(P[:,0]<x-9)&(P[:,0]>x-27)];right=P[(P[:,0]>x+11)&(P[:,0]<x+32)]
  if min(len(left),len(right))<10:continue
  a,b=line(left),line(right)
  if a[0]>=-.25 or b[0]<=.25:continue
  u=(b[1]-a[1])/(a[0]-b[0]);v=np.polyval(a,u)
  if abs(u-x)>12 or abs(v-y)>12:continue
  obs[k]=np.array([u,v]);edges[k]={'leftSlope':float(a[0]),'rightSlope':float(b[0]),'roofApexPx':[float(u),float(v)],'edgePoints':int(len(P))}
 train=[k for k in obs if k not in reserve];assert len(train)>=4,(name,obs)
 A=np.zeros((3,3));b=np.zeros(3)
 for k in train:
  C,v=ray(k,obs[k]);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@C
 X=np.linalg.lstsq(A,b,rcond=None)[0];X=least_squares(lambda X:np.concatenate([project(k,X)-obs[k] for k in train]),X,loss='soft_l1',f_scale=1.).x
 err={k:float(np.linalg.norm(project(k,X)-u)) for k,u in obs.items()}
 # Footprint candidates ranked by closest perimeter point, not guessed from name.
 fit=[]
 for q,P in buildings:
  p=X[[0,2]];dist=0. if PolyPath(P).contains_point(p) else min(np.linalg.norm(p-(a+np.clip((p-a)@(b-a)/max((b-a)@(b-a),1e-9),0,1)*(b-a))) for a,b in zip(P[:-1],P[1:]))
  if dist<120:fit.append({'way':q['id'],'tags':q['tags'],'distanceToFootprintM':float(dist),'boundsXZ':[P.min(0).tolist(),P.max(0).tolist()]})
 fit.sort(key=lambda q:q['distanceToFootprintM'])
 rows[name]={'roofWorldM':X.tolist(),'trainCameras':train,'trainMedianPx':float(np.median([err[k] for k in train])),'reservePx':{str(k):err[k] for k in obs if k not in train},'edges':edges,'nearbyMapCandidates':fit[:5]}
 print(name,rows[name]['roofWorldM'],rows[name]['trainMedianPx'],rows[name]['reservePx'], [(q['way'],q['tags'].get('name'),q['distanceToFootprintM']) for q in fit[:5]])
 out=Image.new('RGB',(1440,220*((len(obs)+5)//6)),'#222222');dr=ImageDraw.Draw(out)
 for i,(k,u) in enumerate(obs.items()):
  im=Image.open(d/f'view-{k}.jpg');g=ImageDraw.Draw(im);v=project(k,X);g.ellipse((u[0]-2,u[1]-2,u[0]+2,u[1]+2),outline='white',width=1);g.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=1)
  im=im.crop((int(u[0]-60),int(u[1]-40),int(u[0]+60),int(u[1]+60))).resize((240,200));x=i%6*240;y=i//6*220;out.paste(im,(x,y+20));dr.text((x+3,y+2),f'{k}: {"reserved" if k in reserve else "train"} {err[k]:.2f}px',fill='white')
 out.save(d/f'{name}-fit-939-private.jpg',quality=93)
(d/'far-peaks-939-public.json').write_text(json.dumps({'towers':rows,'mapSource':'https://api.openstreetmap.org/api/0.6/map.json?bbox=121.4775,31.2371,121.4800,31.2386','limits':'Measured peak location from partly occluded source-only viewpoints. Limited depth baseline makes geographic identity uncertain; compare real footprint, published name/roof shape, and reserved reprojection before building. Whole-panorama holdouts excluded.'},indent=2))
