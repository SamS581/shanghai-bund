"""Independent Shanghai International Convention Center body and two globes.
Map-derived footprint and engineering dimensions; no source image pixels embedded.
Run python quality-pilot-387/journey-expansion-1493/convention-center-physical-candidate/build_convention.py
"""
from pathlib import Path
import json, math, numpy as np, xml.etree.ElementTree as ET
D=Path(__file__).resolve().parent;P=D.parent
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];G=json.load(open(P/'elevated-city-1506/city-mesh-1510-public.json'))['groundDatumY']
r=ET.parse(P/'map/journey-corridor.osm').getroot();ns={x.get('id'):[float(x.get('lon')),float(x.get('lat'))]for x in r.findall('node')}
def way(i):
 a=np.array([ns[x.get('ref')]for x in r.find(f"way[@id='{i}']").findall('nd')]);a[:,0]=(a[:,0]-o['lon'])*o['metersPerDegLon'];a[:,1]=(o['lat']-a[:,1])*o['metersPerDegLat'];return a[:-1]
p=way(40778072);dome=way(164972678)
def circle(q):
 c0=q.mean(0);x=q-c0;t=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],np.sum(x*x,1),rcond=None)[0];c=c0+t[:2];R=np.sqrt(t[2]+np.dot(t[:2],t[:2]));return c,float(R),float(np.sqrt(np.mean((np.linalg.norm(q-c,axis=1)-R)**2)))
north,Rn,en=circle(p[3:20]);south,Rs,es=circle(dome)
V=[];F=[];M=[];GR=[];group=0
# Night values are source-informed proxies, independent of time-specific light shows.
mat=[
 dict(name='ivory microcrystalline granite cladding',rgb=[.78,.77,.72],roughness=.56,metallic=0),
 dict(name='cream stone trim',rgb=[.86,.84,.78],roughness=.56,metallic=0),
 dict(name='silver aluminum mullions',rgb=[.50,.54,.55],roughness=.34,metallic=.82),
 dict(name='dark gray recessed glass windows',rgb=[.075,.12,.14],roughness=.15,metallic=.25),
 dict(name='globe blue-gray ocean glazing',rgb=[.15,.27,.31],roughness=.16,metallic=.28),
 dict(name='globe muted teal emerald land glazing',rgb=[.12,.29,.27],roughness=.15,metallic=.25),
 dict(name='globe pale silver-gray land glazing',rgb=[.42,.52,.52],roughness=.21,metallic=.18),
 dict(name='globe copper-orange China marker',rgb=[.55,.30,.18],roughness=.27,metallic=.10),
 dict(name='light roof membrane',rgb=[.67,.66,.63],roughness=.85,metallic=0),
 dict(name='gray paved/stone podium',rgb=[.42,.43,.43],roughness=.80,metallic=0),
 dict(name='warm-lit hotel window',rgb=[.53,.34,.17],roughness=.23,metallic=.08,nightEmission=[.88,.43,.15]),
 dict(name='warm-white linear facade accent',rgb=[.70,.70,.64],roughness=.42,metallic=.0,nightEmission=[1.8,1.65,1.42]),
 dict(name='cool-white globe grid fixture',rgb=[.62,.75,.77],roughness=.3,metallic=.2,nightEmission=[1.2,1.5,1.65]),
 dict(name='roof mechanical unit',rgb=[.39,.41,.40],roughness=.56,metallic=.35),
 dict(name='glass entrance canopy',rgb=[.42,.65,.63],roughness=.09,metallic=.1,transmission=.65,alpha=.35,ior=1.46),
]
rng=np.random.default_rng(1641)
def xyz(q,h):return np.array([q[0],G+h,q[1]])
def add(v,f,m):
 k=len(V);V.extend(v)
 for a in f:
  for i in range(1,len(a)-1):F.append((k+a[0],k+a[i],k+a[i+1]));M.append(m);GR.append(group)
def quad(p,m):add(p,[(0,1,2,3)],m)
def unit(x):return x/np.linalg.norm(x)
def box(c,u,v,w,m):
 c,u,v,w=map(np.array,(c,u,v,w));a=[c+i*u+j*v+k*w for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(a,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def rod(a,b,r,m,n=6):
 a,b=np.array(a),np.array(b);d=unit(b-a);u=unit(np.cross(d,[1.,0,0] if abs(d[0])<.8 else [0,1.,0]));v=np.cross(d,u);ang=np.arange(n)*2*np.pi/n;ring=r*(np.cos(ang)[:,None]*u+np.sin(ang)[:,None]*v)
 add(np.r_[a+ring,b+ring],[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]+[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))],m)
def xz3(x):return np.array([x[0],0,x[1]])
def area(a):return np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))/2
def ear(a):
 def cross(x,y):return x[0]*y[1]-x[1]*y[0]
 ids=list(range(len(a))) if area(a)>0 else list(reversed(range(len(a))));f=[]
 while len(ids)>3:
  ok=False
  for k,j in enumerate(ids):
   i,l=ids[k-1],ids[(k+1)%len(ids)];A,B,C=a[[i,j,l]]
   if cross(B-A,C-A)<1e-8:continue
   if any(min(cross(B-A,a[z]-A),cross(C-B,a[z]-B),cross(A-C,a[z]-C))>=-1e-8 for z in ids if z not in (i,j,l)):continue
   f.append((i,j,l));ids.pop(k);ok=True;break
  if not ok:raise ValueError('non-simple polygon')
 f.append(tuple(ids));return f
# Preserve all mapped perimeter vertices, but separate sphere bases from main rectilinear block.
# Main roof follows exact source map non-circular edges; chords across the
# dome attachments are clearly inferred internal intersection seams.
ix=[0,1,2,3,19,20,21,22,23,24,25,35,36];body=p[ix]
mainH=40.;add([xyz(a,mainH) for a in body],ear(body),8)
add([xyz(a,0)for a in body],ear(body),9)
# wall plane patches; west-facing frontage uses tall arched bays observed on 2026 source
# map body orientation determines normals; rectangular eastern side per 2013 rooftop reference.
def segment(a,b,west):
 L=float(np.linalg.norm(b-a));t=unit(b-a);n=np.array([-t[1],t[0]])*(1 if area(body)<0 else -1)
 def pt(s,h,offset=0):return xyz(a+t*s+n*offset,h)
 if not west:
  # regular rear hotel/multipurpose facade, broad gray/green windows.
  quad([pt(0,0),pt(L,0),pt(L,mainH),pt(0,mainH)],0)
  count=max(1,round(L/4.0));step=L/count
  for j in range(count):
   s=(j+.5)*step;w=min(2.8,step*.74)
   for k in range(9):
    y=3.2+k*3.76;hh=2.45
    m=10 if rng.random()<.19 else 3
    quad([pt(s-w/2,y,.031),pt(s+w/2,y,.031),pt(s+w/2,y+hh,.031),pt(s-w/2,y+hh,.031)],m)
    rod(pt(s,y,.061),pt(s,y+hh,.061),.055,2)
    rod(pt(s-w/2,y+hh*.48,.061),pt(s+w/2,y+hh*.48,.061),.044,2)
    for du in [-w/2,w/2]:rod(pt(s+du,y,.072),pt(s+du,y+hh,.072),.055,2)
   # thin full-height shallow facade ribs, with gray slab boundaries.
   if j%2==0:box(pt(s-step/2,mainH/2,.13),xz3(t)*.13,[0,mainH/2,0],xz3(n)*.15,1)
  for h in [1.2,6.,mainH-1.20,mainH-.15]:
   box(pt(L/2,h,.18),xz3(t)*L/2,[0,.16,0],xz3(n)*.22,1)
  # 2013 image long landward green glass canopy; no lobby interior.
  if L>100:
   quad([pt(2,4.8,.25),pt(L-2,4.8,.25),pt(L-2,4.2,3.1),pt(2,4.2,3.1)],14)
   for q in np.linspace(2,L-2,22):rod(pt(q,4.8,.25),pt(q,4.2,3.1),.08,2)
  return
 # Arch bays only on curved waterfront wall. Real ten bays across approximate
 # continuous facade; map bends define direction rather than flatten.
 count=max(1,round(L/7.8));step=L/count
 for j in range(count):
  s0=j*step;s1=(j+1)*step;center=(s0+s1)/2;w=step*.58;xl=center-w/2;xr=center+w/2
  bottom=5.0;top=35.0;spring=top-w/2
  # facing opaque surfaces with physically recessed voids and actual arched window shape
  for l,h in [(s0,xl),(xr,s1)]:quad([pt(l,0),pt(h,0),pt(h,mainH),pt(l,mainH)],0)
  quad([pt(xl,0),pt(xr,0),pt(xr,bottom),pt(xl,bottom)],0)
  angles=np.linspace(0,np.pi,21)
  for u,v in zip(angles[:-1],angles[1:]):
   x0=center+w/2*np.cos(u);x1=center+w/2*np.cos(v);y0=spring+w/2*np.sin(u);y1=spring+w/2*np.sin(v)
   quad([pt(x0,y0),pt(x1,y1),pt(x1,mainH),pt(x0,mainH)],0)
   add([pt(center,spring,-.19),pt(x0,y0,-.19),pt(x1,y1,-.19)],[(0,1,2)],3)
   rod(pt(x0,y0,.14),pt(x1,y1,.14),.105,1)
   rod(pt(x0,y0-.20,.24),pt(x1,y1-.20,.24),.06,2)
  # lower separated hotel/convention panes and discrete interior lights.
  ys=np.linspace(bottom,spring,9)
  for k in range(len(ys)-1):
   hh,hh1=ys[k:k+2]
   for q in range(3):
    l=xl+w*q/3;r=xr-w*(2-q)/3
    m=10 if rng.random()<.24 else 3
    quad([pt(l+.04,hh+.06,-.19),pt(r-.04,hh+.06,-.19),pt(r-.04,hh1-.06,-.19),pt(l+.04,hh1-.06,-.19)],m)
   rod(pt(xl,hh,-.10),pt(xr,hh,-.10),.06,2)
  for t0 in np.linspace(xl,xr,4):rod(pt(t0,bottom,-.10),pt(t0,spring,-.10),.06,2)
  for k in [-1,1]:
   z=center+k*w/2;rod(pt(z,bottom,.12),pt(z,spring,.12),.13,1)
  # cream massive raised stone pilasters capped by source-observed projecting cornice.
  for h in [1.6,3.6,mainH-2.9]:
   box(pt(s0,h,.40),xz3(t)*.57,[0,.15,0],xz3(n)*.43,1)
  box(pt(s0,mainH/2,.27),xz3(t)*.35,[0,mainH/2,0],xz3(n)*.33,1)
  for a0 in [-.42,-.21,0,.21,.42]:
   rod(pt(s0+a0,mainH-3.2,.57),pt(s0+a0*.60,mainH-2.75,.72),.07,1)
  # Source 2019 photo white-light accents concentrated on piers/capitals.
  box(pt(s0,3.5,.67),xz3(t)*.17,[0,.08,0],xz3(n)*.15,11)
  box(pt(s0,mainH-2.6,.60),xz3(t)*.21,[0,.06,0],xz3(n)*.10,11)
 for h in [1.10,4.7,mainH-2.0,mainH-.3]:
  box(pt(L/2,h,.20),xz3(t)*L/2,[0,.15,0],xz3(n)*.24,1)
 # roof perimeter trim, actual 2019 narrow warm-neutral highlight only (no program claim)
 rod(pt(0,mainH+.03,.31),pt(L,mainH+.03,.31),.035,11)
for k in range(len(ix)):
 i,j=ix[k],ix[(k+1)%len(ix)]
 # map bend chain p21 to p25 is river-facing, with endpoint links.
 segment(p[i],p[j],i in [20,21,22,23,24])
# Flat roof observed from 90m photo. A small raised mechanical field is estimated,
# explicitly distinct material and lower than globe summits.
center=body.mean(0);d=unit(p[36]-p[35]);perp=np.array([-d[1],d[0]])
for i in range(6):
 q=center+d*(i-2.5)*4.3+perp*6.
 box(xyz(q,mainH+.7),xz3(d)*1.65,[0,.70,0],xz3(perp)*1.1,13)
 for j in [-.8,0,.8]:rod(xyz(q+d*j,mainH+1.42),xyz(q+d*j+perp*.7,mainH+1.42),.06,2)
# Two globe pedestals: circle map fit matches ring bases. Main sphere radii and
# heights are authoritative design source; only portions above podium visible.
def polar(c,r,ang,h):return xyz(c+r*np.array([np.cos(ang),np.sin(ang)]),h)
def ring(c,r0,r1,h0,h1,m,N=96):
 t=np.arange(N)*2*np.pi/N;v=[polar(c,r0,a,h0)for a in t]+[polar(c,r1,a,h1)for a in t]
 add(v,[(i,(i+1)%N,(i+1)%N+N,i+N)for i in range(N)],m)
def disc(c,r,h,m,N=96):
 t=np.arange(N)*2*np.pi/N;add([xyz(c,h)]+[polar(c,r,a,h)for a in t],[(0,i+1,(i+1)%N+1)for i in range(N)],m)
# Rough original continent silhouettes for translucent colored schematic panels.
# Earth's true globe geometry not inferred from a texture: shapes chosen to
# resemble photographed color layout; no public map pixels or exact facade plan.
continent=[
 np.array([[-150,65],[-128,57],[-124,35],[-110,27],[-91,17],[-84,24],[-81,45],[-65,55],[-58,66],[-92,76],[-128,73]]),
 np.array([[-83,10],[-65,12],[-48,5],[-34,-8],[-50,-21],[-63,-50],[-73,-35],[-80,-5]]),
 np.array([[-14,35],[5,36],[30,31],[50,11],[37,-26],[22,-36],[4,-29],[-14,3],[-17,17]]),
 np.array([[-10,36],[11,44],[22,60],[41,70],[95,75],[145,59],[158,45],[143,28],[116,15],[97,5],[76,16],[50,28],[27,40]]),
 np.array([[110,-13],[151,-9],[154,-31],[139,-43],[118,-35]]),
 np.array([[-54,61],[-41,80],[-19,82],[-25,66]])]
def inside(poly,x,y):
 k=False;j=len(poly)-1
 for i in range(len(poly)):
  xi,yi=poly[i];xj,yj=poly[j]
  if ((yi>y)!=(yj>y)) and (x<(xj-xi)*(y-yi)/(yj-yi)+xi):k=not k
  j=i
 return k
def globe(c,baseR,R,top,baseH,rotation,china):
 global group
 # Gray round base and three glazed floors in the shape observed in 2026 photographs.
 ring(c,baseR,baseR,0,baseH,0)
 for h in np.linspace(2.0,baseH-.8,3):
  ring(c,baseR+.025,baseR+.025,h,h+1.75,3)
  for i in range(88):
   a=i*2*np.pi/88;b=a+2*np.pi/88
   if rng.random()<.27:
    quad([polar(c,baseR+.065,a+.006,h+.06),polar(c,baseR+.065,b-.006,h+.06),polar(c,baseR+.065,b-.006,h+1.70),polar(c,baseR+.065,a+.006,h+1.70)],10)
   rod(polar(c,baseR+.08,a,h),polar(c,baseR+.08,a,h+1.75),.075,2)
  ring(c,baseR+.26,baseR+.26,h+1.80,h+2.14,1)
  ring(c,baseR+.16,baseR+.16,h-.22,h-.08,11)
 ring(c,baseR+.20,baseR+.20,baseH-.40,baseH,1)
 disc(c,baseR,baseH,1)
 # spherical profile cap extends from podium top to specified summit.
 yc=top-R;lp0=np.arcsin(np.clip((baseH-yc)/R,-.95,.95))
 Nlon=48;lat=np.r_[np.linspace(lp0,np.pi/2-np.pi/48,22),np.pi/2]
 def pt(a,phi,dr=0):return polar(c,(R+dr)*np.cos(phi),a,yc+(R+dr)*np.sin(phi))
 for j in range(len(lat)-1):
  lo,hi=lat[j:j+2]
  for i in range(Nlon):
   a=i*2*np.pi/Nlon;b=a+2*np.pi/Nlon
   # world geometric graticule, longitude phase inferred from photographed west facade
   lng=((math.degrees((a+b)/2)-rotation+180)%360)-180;ll=math.degrees((lo+hi)/2)
   land=any(inside(a0,lng,ll)for a0 in continent)
   m=5 if land else 4
   if land and (ll<15 or (i+j)%5==0):m=6
   if china and 75<lng<135 and 18<ll<52:m=7
   if hi>=np.pi/2-1e-8:add([pt(a,lo),pt(b,lo),pt(a,hi)],[(0,1,2)],m)
   else:quad([pt(a,lo),pt(b,lo),pt(b,hi),pt(a,hi)],m)
   # real longitudinal/latitudinal glass curtain grid. Thin silver rather than black mesh.
   rod(pt(a,lo,.035),pt(b,lo,.035),.047,2)
   rod(pt(a,lo,.035),pt(a,hi,.035),.048,2)
   if j%3==0:
    # sporadic small grid highlights in source night view
    rod(pt(a,lo,.09),pt(a+.007,lo,.09),.045,12,6)
group=1;globe(north,Rn,25.,51.,12.0,92.,False)
group=2;globe(south,Rs,19.,38.,10.5,80.,True)
# Tests: map circles and independent angular ratio from CC0 Apr2026 source.
# Image x mark estimates from 960 px preview, small globe silhouette 655..880,
# dome center x767; large x223 estimated from intact left semicircle.
camera=np.array([(121.486178-o['lon'])*o['metersPerDegLon'],(o['lat']-31.241431)*o['metersPerDegLat']])
A=north-camera;B=south-camera;sep=math.acos(np.clip(np.dot(unit(A),unit(B)),-1,1))
ratio=(2*math.asin(19/np.linalg.norm(B)))/sep;photo=(880-655)/(767-223)
v=np.asarray(V,'f4');f=np.asarray(F,'i4');m=np.asarray(M,'i2');g=np.asarray(GR,'i2');areas=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
assert np.isfinite(v).all() and areas.min()>1e-7
assert abs(max(v[np.unique(f[g==1]),1])-G-51)<.3
assert abs(max(v[np.unique(f[g==2]),1])-G-38)<.3
assert en<.01 and es<.01 and abs(ratio/photo-1)<.08
np.savez_compressed(D/'convention-center-mesh.npz',vertices=v,triangles=f,material_ids=m,group_ids=g)
rep=dict(status='source-informed independent physical candidate; not final render or survey',osmWayToReplace='40778072',osmDomeWayToReplace='164972678',mapFootprintXZ=p.tolist(),mainRoofPolygonXZ=body.tolist(),mapAreaM2=float(abs(area(p))),mainRoofAreaM2=float(abs(area(body))),gradeY=G,mainBuildingHeightM=mainH,
 globes=[{'side':'north/large','centerXZ':north.tolist(),'mappedBaseRadiusM':Rn,'fitRMSEM':en,'globeRadiusM':25.,'summitAboveGradeM':51.,'assumedPedestalHeightM':12.},{'side':'south/small','centerXZ':south.tolist(),'mappedBaseRadiusM':Rs,'fitRMSEM':es,'globeRadiusM':19.,'summitAboveGradeM':38.,'assumedPedestalHeightM':10.5}],
 sourceCheck={'photo':'https://commons.wikimedia.org/wiki/File:Shanghai_International_Convention_Center_20260417.jpg','author':'DvTor8303 CC0','cameraWGS84':[31.241431,121.486178],'measuredApproxPreviewSmallGlobeWidthPx':225,'measuredApproxPreviewCenterSpacingPx':544,'angularRatioFromMapAndDesignerRadius':ratio,'approxPhotoRatio':photo,'relativeDifferencePct':100*abs(ratio/photo-1),'limits':'Manual preview silhouette ratio; no solved image pose or independent rendered RGB error. Small globe fully visible, large center estimated from exposed left semicircle.'},
 mats=mat,counts={'vertices':int(len(v)),'triangles':int(len(f)),'minTriangleDoubleAreaM2':float(areas.min()),'perGroupTriangles':{str(i):int(np.sum(g==i))for i in range(3)}},
 materialNames=mat,groups={'0':'main hall and roof','1':'north globe and cylindrical plinth','2':'south globe and cylindrical plinth'},
 sources=[{'url':'https://www.ziad.cn/product/13.html','supports':'project design record: 40m main building, 50m and 38m sphere diameters, 11 levels'},
 {'url':'https://expo.sww.sh.gov.cn/browser/detail.jspx?code=402881e144722a710144762b4a07000c','supports':'municipal expo page: 51m/38m summits and silver microcrystalline stone/glass finishes; its statement both diameters 50m conflicts design record and map/reference proportions, rejected'},
 {'url':'https://commons.wikimedia.org/wiki/File:Shanghai_International_Convention_Center_20260417.jpg','credit':'DvTor8303 CC0','supports':'2026 actual west curved ivory façade, arch bays, gray/green colored gridded globe glazing, copper China panel'},
 {'url':'https://commons.wikimedia.org/wiki/File:Shanghai_International_Conference_Center,_Huangpu_River_and_the_Bund.jpg','credit':'Daniel Case CC BY-SA3','supports':'2013 elevated view large flat roof with machinery, glass canopy and repeated rear glazing'},
 {'url':'https://commons.wikimedia.org/wiki/File:DSC00237上海国际会议中心.jpg','credit':'Ding Kezhong CC BY-SA4','supports':'2019 actual night cool-white globe grid, white stone pier uplights, scattered warm windows; no claim of current exact lighting program'},
 {'url':'https://www.openstreetmap.org/way/40778072','credit':'OSM ODbL1.0','supports':'actual mapped overall outline, arc radii and center coordinates'}],
 limitations=['No current calibrated source camera projection or image texture embedded. Exact roof levels, rear windows, pedestal vertical dimensions, arch bay rhythm and glass grid count are estimated from appearances.',
 'Globe graticules and color shapes are schematic analytic shapes, not a traced exact world-map facade. Source 2026 small globe copper marker visually corroborated.',
 'Night emission values are opt-in approximate materials; do not interpret as measured current lighting sequence or enable during day.',
 'Do not leave old city prism or separate dome mesh inside candidate; replace both mapped legacy objects. Far adjacent building/context unchanged.',
 'No interior modeled; exterior roof is visual geometry, no visitor access implied.'])
# Independent rasterized union footprint consistency, quarter-metre cells.
def maskpoly(poly,pts):
 x,z=pts.T;ins=np.zeros(len(pts),bool)
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  if abs(b[1]-a[1])<1e-9:continue
  ins^=((a[1]>z)!=(b[1]>z))&(x<(b[0]-a[0])*(z-a[1])/(b[1]-a[1])+a[0])
 return ins
x,z=np.meshgrid(np.arange(p[:,0].min()-3,p[:,0].max()+3,.25),np.arange(p[:,1].min()-3,p[:,1].max()+3,.25))
q=np.c_[x.ravel(),z.ravel()]
target=maskpoly(p,q);union=maskpoly(body,q)|(np.linalg.norm(q-north,axis=1)<Rn)|(np.linalg.norm(q-south,axis=1)<Rs)
overlap=target&union
rep['footprintUnionCheck']={'sampleGridM':.25,'mappedAreaM2':float(target.sum()*.0625),'candidateAreaM2':float(union.sum()*.0625),'overlapM2':float(overlap.sum()*.0625),'mappedCoveragePct':float(100*overlap.sum()/target.sum()),'candidateWithinMappedPct':float(100*overlap.sum()/union.sum())}
assert rep['footprintUnionCheck']['mappedCoveragePct']>99.5 and rep['footprintUnionCheck']['candidateWithinMappedPct']>99.5
(D/'convention-center-public.json').write_text(json.dumps(rep,indent=2));print({k:rep[k]for k in ('mapAreaM2','mainRoofAreaM2','globes','sourceCheck','counts')})
