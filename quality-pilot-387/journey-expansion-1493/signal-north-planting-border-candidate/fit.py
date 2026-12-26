import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent; J=D.parent
Ca=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
def unit(x):return x/np.linalg.norm(x)
def basis(c):
 f=unit(np.array([153.,16.,500.])-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);return f,r,u
def proj(c,p,W=750,H=550,F=430):
 f,r,u=basis(c);q=np.asarray(p)-c
 return np.stack([W/2-.5+F*q@r/(q@f),H/2-.5-F*q@u/(q@f)],-1)
def ray(c,p,W=750,H=550,F=430):
 f,r,u=basis(c);return unit(f+r*(p[0]-(W/2-.5))/F+u*((H/2-.5)-p[1])/F)
# visible hedge front bottoms (points on outline, not identities) and lawn promenade-side edge, which is partially occluded.
hedge={55:[[440,535],[481,524],[535,512],[575,499],[610,491],[638,486],[663,480]],
58:[[401,500],[440,497],[475,491],[520,475],[560,462],[588,454],[620,446],[632,443]],
62:[[502,439],[519,431],[535,425],[553,419],[574,412]],
65:[[509,403],[522,397],[535,392]],
68:[[486,380],[498,376],[510,372]],69:[[480,380],[494,376],[505,372]]}
# right side lawn edge only where unobscured, approximate bounds
lawn={55:[[592,548],[610,539],[632,526],[651,513],[675,500]],
58:[[516,510],[544,501],[560,488],[581,477],[606,464],[624,455]],
62:[[557,433],[568,425],[580,419],[588,413]],
65:[[553,411],[559,405],[564,399]],
68:[[518,383],[524,379]],69:[[511,380],[516,377]]}
O=np.array([175.,500.])
def endpoints(p):
 t,off,y=p;d=np.array([np.cos(t),np.sin(t)]);n=np.array([-d[1],d[0]])
 a=O+n*off; v=np.array([d[0],0,d[1]])
 return np.array([a[0],y,a[1]])+np.array([-120,120])[:,None]*v
def lineerr(p,data):
 q=endpoints(p);out=[]
 for i,obs in data.items():
  a,b=proj(Ca[i],q);v=unit(b-a);out.extend((np.asarray(obs)-a)@np.array([-v[1],v[0]]))
 return out
for name,data in [('hedge',hedge),('lawn',lawn)]:
 best=None
 for t in [1,-2.1]:
  z=least_squares(lambda p:lineerr(p,{i:v for i,v in data.items() if i!=69}),[t,0,0],loss='soft_l1',f_scale=3,max_nfev=150)
  if best is None or z.cost<best.cost:best=z
 print(name,best.x,best.cost,'train',np.median(np.abs(lineerr(best.x,{i:v for i,v in data.items() if i!=69}))),'69',lineerr(best.x,{69:data[69]}))
 print('line', endpoints(best.x))
 for i,obs in data.items():print(i,'err',np.round(lineerr(best.x,{i:obs}),1))
for key,data,Y in [('hedge',hedge,-2.21),('lawn',lawn,-1.99)]:
 print(key)
 for i,obs in data.items():
  pts=[]
  for pp in obs:
   rr=ray(Ca[i],pp);q=Ca[i]+rr*(Y-Ca[i][1])/rr[1];pts.append(np.round(q[[0,2]],2))
  print(i,pts)
# common physical direction fit, two offsets and common grass height
def errs_joint(q,exclude=69):
 t,oh,ol,y=q
 return np.r_[lineerr([t,oh,y],{i:v for i,v in hedge.items() if i!=exclude}),lineerr([t,ol,y],{i:v for i,v in lawn.items() if i!=exclude})]
r=least_squares(errs_joint,[1.,-2.,-6.,-2.],loss='soft_l1',f_scale=3)
print('joint',r.x,'train median',np.median(np.abs(errs_joint(r.x))), '69',lineerr([r.x[0],r.x[1],r.x[3]],{69:hedge[69]}),lineerr([r.x[0],r.x[2],r.x[3]],{69:lawn[69]}))
rows={x['id']:x for x in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))}
C2=np.array(rows['2248926842645933']['candidateCameraLocalM'])
print('res C',C2)
t,oh,ol,y=r.x;d=np.array([np.cos(t),np.sin(t)]);n=np.array([-d[1],d[0]])
for key,off in [('h',oh),('l',ol)]:
 arr=[]
 for i,pts in (hedge if key=='h' else lawn).items():
  ss=[]
  for p in pts:
   rr=ray(Ca[i],p);Q=Ca[i]+rr*(y-Ca[i][1])/rr[1];ss.append((Q[[0,2]]-O)@d)
  print(key,i,min(ss),max(ss));arr.extend(ss)
 for s in [-22,-18,-12,-5,0,6]:
  X=O+n*off+d*s;print(key,s,X,proj(C2,[X[0],y,X[1]],800,650,410))
top={55:[[443,502],[479,493],[520,484],[562,479],[600,472],[635,467],[658,465]],
58:[[405,477],[441,466],[476,459],[518,454],[553,445],[590,440],[616,436]],
62:[[506,417],[531,411],[551,408],[570,403]],
65:[[511,389],[525,384],[536,381]],
68:[[487,363],[501,360]],69:[[481,360],[496,358]]}
# top line offset free, likely behind grass-side base line
z=least_squares(lambda v:lineerr([t,v[0],v[1]],{i:p for i,p in top.items() if i!=69}),[oh+0.5,y+1.],loss='soft_l1',f_scale=3)
print('top fit',z.x,'height',z.x[1]-y,'offset',z.x[0]-oh,'train med',np.median(np.abs(lineerr([t,*z.x],{i:p for i,p in top.items() if i!=69}))),'69',lineerr([t,*z.x],{69:top[69]}))
# Reprojection independent whole photo reserve2: line error in projected image. Picks only unobscured visible edge, not used in fit.
reserve={
 'hedge':[[490,520],[535,507],[575,494],[604,485],[620,480]],
 'lawn':[[557,522],[577,513],[597,505],[614,497],[627,490]],
 'top':[[490,490],[535,482],[575,472],[604,469],[620,466]]}
for label,v in [('hedge',[t,oh,y]),('lawn',[t,ol,y]),('top',[t,*z.x])]:
 U=proj(C2,endpoints(v),800,650,410);a,b=U;dv=unit(b-a);e=(np.array(reserve[label])-a)@np.array([-dv[1],dv[0]])
 print('reserve2',label,np.round(e,2),'med',np.median(np.abs(e)))
for i in [55,58,62]:
 print('crown stations',i)
 for p in top[i]:
  rr=ray(Ca[i],p);Q=Ca[i]+rr*(z.x[1]-Ca[i][1])/rr[1];print(np.round((Q[[0,2]]-O)@d,1),end=' ')
 print()
# Conservative overlapping visible interval: all hedge/lawn span endpoints are bounds of manually identified line samples.
# Keep only common longitudinal intervals with at least 3 training photo spans on BOTH edges.
span={}
for label,data in [('hedge',hedge),('lawn',lawn)]:
 span[label]={}
 for i,pts in data.items():
  if i==69:continue
  ss=[]
  for pp in pts:
   rr=ray(Ca[i],pp);Q=Ca[i]+rr*(y-Ca[i][1])/rr[1];ss.append(float((Q[[0,2]]-O)@d))
  span[label][i]=[min(ss),max(ss)]
ss=np.arange(-30,15,.02)
keep=np.ones(len(ss),bool)
for v in span.values():keep&=sum((ss>=a)&(ss<=b) for a,b in v.values())>=3
s0,s1=float(ss[keep].min()),float(ss[keep].max());print('three-view both edge interval',s0,s1)
# Crown row width is estimate; grass-facing side anchored to observed lower silhouette.
# Never claim unseen back edge, root or terrain accuracy.
import math
V=[];F=[];M=[];UV=[]
def add(v,faces,m):
 a=len(V);V.extend(v)
 for face in faces:
  F.append(tuple(a+i for i in face));M.append(m)
def xyz(s,o,Y):
 X=O+d*s+n*o;return [X[0],Y,X[1]]
def boxstrip(s0,s1,o0,o1,Y,th,m):
 a=[xyz(s0,o0,Y),xyz(s1,o0,Y),xyz(s1,o1,Y),xyz(s0,o1,Y)]
 add(a+[list(np.array(p)-[0,th,0])for p in a],[(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)],m)
def save(name):
 v=np.asarray(V,np.float32);f=np.asarray(F,np.int32);m=np.asarray(M,np.int16)
 # Ensure positive volume for each exported closed collection using consistent face orientation.
 vol=np.sum(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])))/6
 if vol<0:f=f[:,[0,2,1]]
 uv=v[f][:,:,[0,2]]/2
 np.savez_compressed(D/name,V=v,F=f,M=m,UV=uv)
 from collections import Counter
 e=Counter(tuple(sorted((int(a),int(b)))) for tr in f for a,b in zip(tr,np.roll(tr,-1)))
 return dict(vertices=len(v),triangles=len(f),closedEdgeCount=sum(k==2 for k in e.values()),nonManifoldEdgeCount=sum(k!=2 for k in e.values()),signedVolumeM3=float(abs(vol)))
boxstrip(s0,s1,ol,oh,y,.08,0);grassmesh=save('north-lawn-supported-unselected.npz');V.clear();F.clear();M.clear()
rng=np.random.default_rng(63)
# Truncated bounds leave ends unresolved. A low rounded topiary row, individual stem geometry unknown.
def ellipsoid(s,o,ground,rx,ro,h,m):
 v=[xyz(s,o,ground),xyz(s,o,ground+h)]
 # latitude rings, nonzero bottom and top poles
 L=9;K=24
 for j in range(1,L):
  p=math.pi*j/L
  for i in range(K):
   a=2*math.pi*i/K; k=1+.035*rng.normal()
   v.append(xyz(s+rx*math.sin(p)*math.cos(a)*k,o+ro*math.sin(p)*math.sin(a)*k,ground+h*(1-math.cos(p))/2))
 faces=[]
 for i in range(K):
  k=(i+1)%K;faces.append((0,2+i,2+k))
  for j in range(L-2):
   a=2+j*K+i;b=2+j*K+k;c=b+K;dd=a+K
   faces.extend([(a,dd,b),(b,dd,c)])
  a=2+(L-2)*K+i;b=2+(L-2)*K+k;faces.append((a,1,b))
 # per component orientation checked before adding
 vv=np.array(v);ff=np.array(faces)
 cv=vv-vv.mean(0);vol=np.sum(np.einsum('ij,ij->i',cv[ff[:,0]],np.cross(cv[ff[:,1]],cv[ff[:,2]])))/6
 if vol<0:ff=ff[:,[0,2,1]]
 add(v,ff,m)
center=z.x[0];height=z.x[1]-y;rad=center-oh
# Approximate individual spacing from training silhouette crown peaks; exact plants not surveyed.
sites=np.arange(s0+1.3,s1-1,2.5)
for s in sites:
 ellipsoid(s,center,y,1.23,rad,height*(1+rng.uniform(-.05,.05)),1+int(rng.integers(0,3)))
hedgemesh=save('north-hedge-supported-unselected.npz')
def reserveerr(label,v):
 a,b=proj(C2,endpoints(v),800,650,410);dv=unit(b-a)
 return ((np.array(reserve[label])-a)@np.array([-dv[1],dv[0]])).tolist()
rep={'description':'Conservative parallel lower grass border and row of rounded evergreen shrub silhouettes. Whole training source69 reserved from this fit, whole appearance reserve2 independently projected; no reuse of heldout colors in assets. No navigation or full border claim.','frame':'project local XYZ meters, Y up','training':[55,58,62,65,68],'reservedTrainingCapture':69,'appearanceReserveId':'2248926842645933','originXZ':O.tolist(),'directionXZ':d.tolist(),'normalXZ':n.tolist(),'grassY':float(y),'hedgeGrassEdgeOffset':float(oh),'promenadeGrassEdgeOffset':float(ol),'lawnWidthM':float(oh-ol),'lawnCornersXYZ':[xyz(s0,ol,y),xyz(s1,ol,y),xyz(s1,oh,y),xyz(s0,oh,y)],'stationRangeM':[s0,s1],'threePhotoPerEdgeSpanM':span,'lawnAreaM2':float((s1-s0)*(oh-ol)),'crownTopY':float(z.x[1]),'crownCenterOffset':float(center),'crownHeightM':float(height),'approximateHedgeSitesXYZ':[xyz(s,center,y)for s in sites],'edgeTrainingMedianPx':float(np.median(np.abs(errs_joint(r.x)))),'crownTrainingMedianPx':float(np.median(np.abs(lineerr([t,*z.x],{i:p for i,p in top.items() if i!=69})))),'reserve2SignedLineResidualPx':{label:reserveerr(label,v)for label,v in [('hedge',[t,oh,y]),('lawn',[t,ol,y]),('top',[t,*z.x])]},'reserve69SignedLineResidualPx':{label:lineerr(v,{69:data[69]})for label,v,data in [('hedge',[t,oh,y],hedge),('lawn',[t,ol,y],lawn),('top',[t,*z.x],top)]},'meshAudits':{'lawn':grassmesh,'hedge':hedgemesh},'materials':[{'name':'short bright lawn','rgb':[.10,.27,.035],'roughness':.9},{'name':'dark evergreen leaf','rgb':[.022,.06,.021],'roughness':.85},{'name':'dark olive green foliage','rgb':[.035,.085,.025],'roughness':.85},{'name':'deep evergreen green','rgb':[.029,.07,.023],'roughness':.85}],'uncertainties':'Only line envelopes are estimated from photos. Lawn elevation is an approximate horizontal fit, not surveyed terrain. Hidden planted border back edge, individual shrubs, leaf texture, endpoint connector and underlying curb remain inferred or omitted. No grass beyond both-edge three-camera span. Ground overlap and ray clearance must be checked by integrator; foliage shells are visual proxies only, prefer leaf detail or mesh from existing foliage system within measured envelope.'}
(D/'north-planting-border-public.json').write_text(json.dumps(rep,indent=2));print('output',rep['lawnAreaM2'],len(sites),grassmesh,hedgemesh)
