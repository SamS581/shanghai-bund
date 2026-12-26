"""Independent, dimension-constrained Oriental Pearl Tower physical
candidate. OSM footprints set shaft orientation; published engineering
dimensions set height/radii. Corrected 2026 near-view axis stays candidate
until actual east/west render comparisons. No unlicensed photo textures."""
from pathlib import Path
import json,math,xml.etree.ElementTree as ET,numpy as np
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-tower-physical-1546';D.mkdir(exist_ok=True)
g=json.load(open(P/'journey-map-plan-1493-public.json'));o=g['originWGS84'];root=ET.parse(P/'map/pearl-context.osm').getroot();ns={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in root.findall('node')};ways={q.get('id'):q for q in root.findall('way')}
fit=json.load(open(P/'pearl-ring-tower-calibration-1529/fixed-height-axis-1534-public.json'));A=np.array(fit['candidateAxisXZ']);base=float(fit['assumedBaseGradeY'])
def polygon(id):
 v=np.array([ns[q.get('ref')]for q in ways[str(id)].findall('nd')]);v[:,0]=(v[:,0]-o['lon'])*o['metersPerDegLon'];v[:,1]=(o['lat']-v[:,1])*o['metersPerDegLat'];return v[:-1]
shaft_polys=[polygon(i) for i in range(520990194,520990197)];centers=np.array([q.mean(0)for q in shaft_polys]);Cmap=centers.mean(0);shift=A-Cmap
V=[];F=[];M=[];colors=[];rg=np.random.default_rng(1536)
# materials: 0 concrete, 1 silver cladding, 2/3/4 burgundy panels,
# 5 dark glazing, 6 silver structural mullions, 7 trim/rail, 8 deck,
# 9 red service glazing, 10 small light bulbs, 11 actual glass wall,
# 12 white antenna, 13 red antenna marking, 14 dark concrete seams,
# 15 violet lighting nodes, 16 amber ring beam, 17 gray podium.
def add(v,f,m):
 k=len(V);V.extend(v);F.extend([tuple(k+i for i in q)for q in f]);M.extend(m if isinstance(m,list)else [m]*len(f))
def cyl(a,b,r0,r1,m,n=32):
 a=np.array(a,float);b=np.array(b,float);d=b-a;L=np.linalg.norm(d)
 if L<1e-6:return
 d/=L;h=np.array([1.,0,0])if abs(d[0])<.8 else np.array([0.,0.,1.]);u=np.cross(d,h);u/=np.linalg.norm(u);w=np.cross(d,u);t=np.arange(n)*2*np.pi/n
 v=list(a+r0*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*w))+list(b+r1*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*w))+[a,b];f=[];m0=[]
 for i in range(n):
  j=(i+1)%n;f.extend([(i,j,j+n,i+n),(2*n,j,i),(2*n+1,i+n,j+n)]);m0.extend([m,m,m])
 add(np.array(v).tolist(),f,m0)
def xyz(xz,h):return [float(xz[0]),float(base+h),float(xz[1])]
def box(c,u,v,w,m):
 c=np.array(c);u=np.array(u);v=np.array(v);w=np.array(w);p=[(c+i*u+j*v+k*w).tolist()for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(p,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def sphere(center,r,ny=44,nx=96,style='large'):
 C=np.array(center,float);v=[];faces=[];mat=[];theta=np.arange(nx)*2*np.pi/nx
 # Avoid degenerate pole faces: explicit pole + rings, staggered longitudes.
 v.append((C+[0,-r,0]).tolist())
 lat=np.linspace(-np.pi/2,np.pi/2,ny+1)[1:-1]
 for j,p in enumerate(lat):
  ang=theta+(j%2)*np.pi/nx;v.extend((C+np.stack([r*np.cos(p)*np.cos(ang),np.full(nx,r*np.sin(p)),r*np.cos(p)*np.sin(ang)],1)).tolist())
 v.append((C+[0,r,0]).tolist())
 for i in range(nx):faces.append((0,1+(i+1)%nx,1+i));mat.append(1)
 gridEdges=set();bulbs=[]
 for j in range(len(lat)-1):
  y=(np.sin(lat[j])+np.sin(lat[j+1]))*.5
  for i in range(nx):
   i2=(i+1)%nx;a=1+j*nx+i;b=1+j*nx+i2;c=1+(j+1)*nx+i;d=1+(j+1)*nx+i2
   if j%2==0:tr=[(a,b,c),(b,d,c)]
   else:tr=[(a,b,d),(a,d,c)]
   glazed=(-.22<y<.72) if style=='large' else (-.57<y<.69) if style=='small'else False
   for q in tr:
    faces.append(q);mat.append(int(rg.choice([2,3,4],p=[.60,.27,.13]))if glazed else 1)
    if glazed:
     for x0,x1 in zip(q,q[1:]+q[:1]):gridEdges.add(tuple(sorted([x0,x1])))
   if glazed and i%2==0 and j%2==0:bulbs.append(a)
 for i in range(nx):faces.append((len(v)-1,1+(len(lat)-1)*nx+i,1+(len(lat)-1)*nx+(i+1)%nx));mat.append(1)
 add(v,faces,mat)
 # Thin metal geodesic framing, separate highlights. Geometry follows
 # actual sphere; real panel count unknown. Night source shows lit nodes.
 v=np.array(v);thick=.065 if style=='large'else .04
 for i,j in gridEdges:
  a=C+(v[i]-C)*1.002;b=C+(v[j]-C)*1.002;cyl(a,b,thick,thick,6,n=5)
 for i in bulbs:
  p=C+(v[i]-C)*1.004;u=(p-C)/r;cyl(p,p+u*.115,.105 if style=='large'else .075,.090,10,n=5)
 # The actual photographed horizontal steel rings visibly bound glazing.
 if style in ['large','small']:
  for frac in [-.23,.73]:
   y=C[1]+r*frac;rr=r*math.sqrt(1-frac**2)*1.005
   annular(C[[0,2]],y,rr-.12,rr+.12,.20,6,128)
def annular(c,y,rin,rout,t,m,n=128):
 ang=np.arange(n)*2*np.pi/n;v=[]
 for a in ang:
  for rr,yy in [(rin,y-t/2),(rout,y-t/2),(rout,y+t/2),(rin,y+t/2)]:v.append([c[0]+rr*math.cos(a),yy,c[1]+rr*math.sin(a)])
 f=[]
 for i in range(n):
  j=(i+1)%n
  for q in range(4):f.append((4*i+q,4*j+q,4*j+(q+1)%4,4*i+(q+1)%4))
 add(v,f,m)
# Three actual vertical concrete shafts; published 9m diameter.
# Horizontal position map-derived, adjusted new local axis. Real main
# columns run into upper sphere.
for c in centers+shift:
 cyl(xyz(c,0),xyz(c,275),4.5,4.5,0,n=72)
 # Subtle shell ring seam lines at estimated construction lift spacing.
 for h in np.arange(4,260,4.1):
  if 68<h<118:continue
  annular(c,base+h,4.495,4.514,.024,14,64)
# Three 7m inclined supports fit mapped segmented footprints; constrain
# orientation from nine OSM levels and derive actual grade→93m endpoints.
groups=[list(range(524195833,524195843)),list(range(524195843,524195860)),list(range(524195861,524195879))]
supports=[]
for ids in groups:
 h=[];xy=[]
 for id in ids:
  w=ways.get(str(id))
  if w is None:continue
  tags={q.get('k'):q.get('v')for q in w.findall('tag')}
  if 'height'not in tags:continue
  high=float(tags['height']);lo=float(tags.get('min_height','0'));h.append((lo+high)/2);xy.append(polygon(id).mean(0))
 h=np.array(h);xy=np.array(xy);co=np.linalg.lstsq(np.c_[h,np.ones(len(h))],xy,rcond=None)[0];end=np.c_[[0,93],np.ones(2)]@co+shift
 a=xyz(end[0],0);b=xyz(end[1],93);cyl(a,b,3.5,3.5,0,n=72)
 supports.append({'sourceParts':len(h),'footXZ':end[0].tolist(),'topXZ':end[1].tolist(),'angleDeg':float(math.degrees(math.atan2(93,np.linalg.norm(end[1]-end[0])))),'mappedFitRMSM':float(np.sqrt(np.mean(np.sum((np.c_[h,np.ones(len(h))]@co-xy)**2,axis=1))))})
# Actual published sphere diameters and elevations, not free landmark
# vertical estimates. Upper sphere latitude aperture is outside 259m deck.
sphere(xyz(A,93),25,ny=44,nx=96,style='large')
sphere(xyz(A,272.5),22.5,ny=44,nx=96,style='large')
sphere(xyz(A,342),7,ny=30,nx=64,style='small')
# Five smaller service pods in central shaft gap from actual source
# appearance; mapped six balcony elevations, independent dimensions.
for id in range(524195879,524195885):
 w=ways[str(id)];tags={q.get('k'):q.get('v')for q in w.findall('tag')};h=float(tags['height']);lo=float(tags['min_height']);v=polygon(id)+shift;c=v.mean(0)
 # Service platform polygon, triangulate convex approximate using fan.
 Y=base+h-.55;vertices=np.c_[v[:,0],np.full(len(v),Y),v[:,1]];n=len(v);p=np.r_[vertices,vertices+[0,-1.0,0],[[c[0],Y,c[1]],[c[0],Y-1,c[1]]]];faces=[]
 for i in range(n):
  j=(i+1)%n;faces.extend([(i,j,j+n,i+n),(2*n,i,j),(2*n+1,j+n,i+n)])
 add(p.tolist(),faces,8)
 for i in range(n):
  j=(i+1)%n;a0=[v[i,0],Y+1.1,v[i,1]];a1=[v[j,0],Y+1.1,v[j,1]];cyl(a0,a1,.063,.063,7,n=8);cyl([v[i,0],Y,v[i,1]],a0,.05,.05,7,n=6)
 # Small silver/black service module in mapped column opening.
 sphere(xyz(A,(lo+h)/2),3.0,ny=14,nx=24,style='pod')
 # Narrow dark maroon panel section on service deck fascia.
# Upper cylindrical mast beneath top sphere, then profiled antenna.
# Actual structural dimensions 3.8m bottom, 0.7m top from design engineer.
cyl(xyz(A,290),xyz(A,350),4.0,2.1,0,n=52)
levels=[(350,1.9,12),(366,1.65,12),(385,1.30,13),(405,1.06,12),(429,.76,13),(451,.50,12),(468,.35,12)]
for i in range(len(levels)-1):
 h,r,m=levels[i];h2,r2,_=levels[i+1];cyl(xyz(A,h),xyz(A,h2),r,r2,m,n=24)
for h in [362,378,403,432,454]:
 annular(A,base+h,max(.36,2.2-(h-350)*.014),max(.50,2.40-(h-350)*.014),.22,6,48)
# Approximate base circular podium, 98m observed OSM footprint envelope;
# separate glass/clamps actual gallery supplied by geometry script.
annular(A,base+2.0,11.0,47.8,1.35,17,144);annular(A,base+.8,10.7,48.5,1.0,1,144)
# Upper external glass deck attached at nominal 259m, not solid sphere.
# External walkway envelope approximate from published 150m circumference.
annular(A,base+258.67,18.6,21.65,.40,8,144);annular(A,base+258.67,23.90,24.1,.40,8,144);annular(A,base+261.64,21.7,24.0,.18,6,144)
for t in np.arange(24)*2*np.pi/24:
 er=np.array([np.cos(t),0,np.sin(t)]);et=np.array([-np.sin(t),0,np.cos(t)]);center0=np.array([A[0],base+258.67,A[1]])+er*22.76;box(center0,er*1.15,et*.10,np.array([0,.20,0]),6)
v=np.asarray(V,'f4');f=np.full((len(F),4),-1,'i4')
for i,q in enumerate(F):f[i,:len(q)]=q
np.savez_compressed(D/'pearl-tower-1546-mesh.npz',V=v,F=f,M=np.asarray(M,'i2'))
rep={'axisXZ':A.tolist(),'baseYAssumed':base,'towerHeightM':468,'verticalShaftDiameterM':9,'inclinSupportDiameterM':7,'lowerSphereDiameterM':50,'lowerSphereCenterHeightM':93,'upperSphereDiameterM':45,'upperSphereCenterHeightM':272.5,'topSphereDiameterM':14,'topSphereCenterHeightM':342,'galleryFloorY':base+259,'inclinedSupportFit':supports,'sourceMapShiftXZ':shift.tolist(),'vertices':len(v),'faces':len(f),'materialsCount':18,'publishedEngineeringSources':['https://www.cnssce.org/50/201308/1220.html','https://tzb.jcu.edu.cn/info/1008/1013.htm','https://photo.china.com.cn/news/2013-11/01/content_30471168_3.htm','https://smgpictures.opg.cn/cn/newsCenter/newsInfo/1579741574330097664.html'],'limits':'Independent metric structural approximation, not survey/engineering design. Glazing band tessellation, small service spheres, rails, lighting and podium detail inferred. Nominal deck base datum provisional; preserve older scene until actual near/far checks. No artistic source photo embedded.'}
(D/'pearl-tower-1546-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
