"""Map and calibrated-photo supported historic signal tower exterior, not a survey.
Run from any cwd with numpy; no source pixel data embedded in outputs.
"""
from pathlib import Path
import json, math, xml.etree.ElementTree as ET
import numpy as np
D=Path(__file__).resolve().parent;P=D.parent
# Manual static silhouette/landmark points in the training-only perspective crops.
# These are not independent withheld whole-view comparisons.
tracks={
'mastTip':[(55,406,65),(58,403,86),(62,398,107),(65,393,124),(68,389,142),(69,388,147)],
'crossbar':[(55,408,92),(58,405,107),(62,399,130),(65,393,144),(68,389,160),(69,388,164)],
'crown':[(55,410,147),(58,405,161),(62,399,180),(65,393,189),(68,389,201),(69,388,204)],
'upperBand':[(55,410,174),(58,407,185),(62,399,198),(65,393,205),(68,389,217),(69,388,219)],
'middleBand':[(55,412,223),(58,407,230),(62,400,238),(65,393,242),(68,390,250),(69,388,253)],
'lowerBand':[(55,414,285),(58,407,285),(62,400,284),(65,394,287),(68,389,282),(69,388,285)],
'basePlatform':[(55,420,358),(58,411,350),(62,400,343),(65,395,335),(68,389,327),(69,388,325)],
'southArchApex':[(58,282,455),(62,326,418),(65,350,402)],
'southDoorSill':[(58,282,495),(62,326,449),(65,350,428)],
'southRoofCrest':[(58,288,374),(62,330,355),(65,354,349)]}
Ca=np.load(P/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
W,H,F=750,550,430
def unit(a):return a/np.linalg.norm(a)
def basis(i):
 f=unit(np.array([153.,16.,500.])-Ca[i]);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);return f,r,u
def project(i,q):
 f,r,u=basis(i);d=q-Ca[i];return np.array([F*(d@r)/(d@f)+W/2-.5,H/2-F*(d@u)/(d@f)-.5])
def fit(obs):
 ds=[];cs=[]
 for i,x,y in obs:
  f,r,u=basis(i);v=unit(f+(x+.5-W/2)/F*r+(H/2-y-.5)/F*u);ds.append(np.eye(3)-np.outer(v,v));cs.append(Ca[i])
 A=np.array(ds);q=np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,cs));e=[float(np.linalg.norm(project(i,q)-[x,y]))for i,x,y in obs];return q,e
measure={}
for k,v in tracks.items():
 q,e=fit(v);loo=[float(np.linalg.norm(project(i,fit(v[:j]+v[j+1:])[0])-[x,y]))for j,(i,x,y)in enumerate(v)]
 measure[k]={'xyz':q.tolist(),'n':len(v),'medianPx':float(np.median(e)),'medianLOOPx':float(np.median(loo))}
keys=['mastTip','crossbar','crown','upperBand','middleBand','lowerBand']
C=np.median([np.array(measure[k]['xyz'])[[0,2]]for k in keys],axis=0)
# street grade inferred slightly below visible door sill; actual promenade is much higher
G=measure['southDoorSill']['xyz'][1]-.15
Y={k:measure[k]['xyz'][1]-G for k in measure}
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];r=ET.parse(P/'map/journey-corridor.osm').getroot();ns={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in r.findall('node')}
way=r.find("way[@id='440730276']");p=np.array([ns[x.get('ref')]for x in way.findall('nd')])[:-1];p[:,0]=(p[:,0]-o['lon'])*o['metersPerDegLon'];p[:,1]=(o['lat']-p[:,1])*o['metersPerDegLat'];mapFootprint=p.copy();D1=unit(p[2]-p[1]);E=np.array([D1[1],-D1[0]]) # longitudinal southeast, transverse northeast/river
V=[];Fa=[];M=[];grp=[];g=0
mat=[
 dict(name='cream painted concrete and pale broad brick joints',rgb=[.81,.77,.66],roughness=.78,metallic=0),
 dict(name='red-brown ceramic brick band',rgb=[.35,.125,.09],roughness=.83,metallic=0),
 dict(name='light cream moulded limestone/concrete',rgb=[.88,.83,.71],roughness=.72,metallic=0),
 dict(name='dark brown timber frame',rgb=[.094,.054,.038],roughness=.64,metallic=0),
 dict(name='dark reflective glazing',rgb=[.075,.085,.08],roughness=.32,metallic=.05),
 dict(name='black iron rail',rgb=[.045,.041,.035],roughness=.53,metallic=.7),
 dict(name='brown glazed lantern cornice',rgb=[.31,.115,.075],roughness=.55,metallic=.1),
 dict(name='aged warm shaft pale stucco',rgb=[.78,.73,.60],roughness=.80,metallic=0),
 dict(name='dim warm evening window/door highlight',rgb=[.94,.61,.29],roughness=.48,metallic=0,emission=[1.2,.60,.24]),
 dict(name='dark flat roof',rgb=[.20,.14,.115],roughness=.74,metallic=0),
 dict(name='red brick inset variation',rgb=[.39,.16,.12],roughness=.82,metallic=0),
 dict(name='weathered base granite',rgb=[.43,.42,.39],roughness=.74,metallic=0)
]
def local(s,t,h):
 x=C+D1*s+E*t;return np.array([x[0],G+h,x[1]])
def polar(rad,a,h):return local(rad*np.cos(a),rad*np.sin(a),h)
def add(v,f,m):
 z=len(V);V.extend(v)
 for a in f:
  for i in range(1,len(a)-1):Fa.append((z+a[0],z+a[i],z+a[i+1]));M.append(m);grp.append(g)
def quad(v,m): add(v,[(0,1,2,3)],m)
def box(c,u,v,w,m):
 c,u,v,w=map(np.array,(c,u,v,w));a=[c+i*u+j*v+k*w for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(a,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def block(s,t,h,ls,lt,lh,m):
 box(local(s,t,h),local(ls/2,0,0)-local(0,0,0),[0,lh/2,0],local(0,lt/2,0)-local(0,0,0),m)
def tube(a,b,r,m,n=8):
 a,b=np.array(a),np.array(b);d=unit(b-a);u=unit(np.cross(d,[1.,0,0]if abs(d[0])<.8 else [0,1.,0]));v=np.cross(d,u);t=np.arange(n)*2*np.pi/n;ring=r*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*v)
 add(np.r_[a+ring,b+ring],[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]+[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))],m)
def ring(r0,r1,h0,h1,m,n=72):
 a=np.arange(n)*2*np.pi/n;v=[polar(r0,x,h0)for x in a]+[polar(r1,x,h1)for x in a]
 add(v,[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)],m)
def disc(r,h,m,n=72):
 a=np.arange(n)*2*np.pi/n;v=[local(0,0,h)]+[polar(r,x,h)for x in a];add(v,[(0,i+1,(i+1)%n+1)for i in range(n)],m)
def arch(xyz,width,bottom,top,m,th=.14):
 # Arch with vertical jambs and radial semicircle coping; xyz maps u,h,depth.
 r=width/2;spring=top-r
 for s in (-1,1):tube(xyz(s*r,bottom,0),xyz(s*r,spring,0),th,m,8)
 for a,b in zip(np.linspace(0,np.pi,22)[:-1],np.linspace(0,np.pi,22)[1:]):tube(xyz(r*np.cos(a),spring+r*np.sin(a),0),xyz(r*np.cos(b),spring+r*np.sin(b),0),th,m,8)
# Annex: observed pale horizontal mortar and striking narrow brick stripes.
# Set extent by south door mark; OSM overall long side is only coarse bounding.
g=0;end=float(np.dot(np.array(measure['southDoorSill']['xyz'])[[0,2]]-C,D1))
tw=3.1;annex0=2.05;annex1=end-1.30;roof=Y['southRoofCrest']-.65
def wall_plane(x0,x1,typ,sign,opens,height):
 # facade stripes are actual geometry. Leave holes around rectangular openings.
 def pt(a,b,d=0):return local(a,sign*(tw+d),b) if typ=='side' else local(annex1+sign*d,a,b)
 cuts=sorted(set([0.,height]+[i for k in opens for i in k[2:]]+[i*.30 for i in range(1,int(height/.30)+1)if i*.30<height]))
 for y0,y1 in zip(cuts[:-1],cuts[1:]):
  if y1-y0<1e-5:continue
  ym=(y0+y1)/2
  horiz=[x0,x1]+[v for o in opens if o[2]<=ym<=o[3]for v in o[:2]]
  horiz=sorted(set(horiz))
  for a,b in zip(horiz[:-1],horiz[1:]):
   if b-a<1e-6 or any(o[0]<(a+b)/2<o[1] and o[2]<ym<o[3]for o in opens):continue
   # Cream base, inset red face tile segments with mortar joints.
   quad([pt(a,y0),pt(b,y0),pt(b,y1),pt(a,y1)],0)
   frac=ym%.60
   if frac<.30:
    n=max(1,int((b-a)/.78));aa=np.linspace(a,b,n+1)
    for i,(aa0,aa1) in enumerate(zip(aa[:-1],aa[1:])):
     if aa1-aa0>.045 and y1-y0>.03:
      quad([pt(aa0+.018,y0+.015,.018),pt(aa1-.018,y0+.015,.018),pt(aa1-.018,y1-.015,.018),pt(aa0+.018,y1-.015,.018)],1 if i%4 else 10)
 for a,b,y0,y1 in opens:
  # recessed window/door pane behind opening; separable timber divisions.
  quad([pt(a,y0,-.14),pt(b,y0,-.14),pt(b,y1,-.14),pt(a,y1,-.14)],4)
  for zz in (a,b,(a+b)/2):tube(pt(zz,y0,-.035),pt(zz,y1,-.035),.045,3)
  for yy in (y0,y1,(y0+y1)/2):tube(pt(a,yy,-.035),pt(b,yy,-.035),.045,3)
  # frame reveal
  for zz in (a,b):quad([pt(zz,y0),pt(zz,y1),pt(zz,y1,-.14),pt(zz,y0,-.14)],2)
  for yy in (y0,y1):quad([pt(a,yy),pt(b,yy),pt(b,yy,-.14),pt(a,yy,-.14)],2)
  if y0>3:
   # wrought iron Juliet balcony and warm subtle inner pane on lower part
   for zz in np.linspace(a,b,7):tube(pt(zz,y0,.14),pt(zz,y0+.70,.14),.016,5,6)
   tube(pt(a,y0+.70,.15),pt(b,y0+.70,.15),.025,5)
# longitudinal broad two bays and short northern opening
winS=[annex0+(annex1-annex0)*f for f in (.26,.70)]
for sgn in (-1,1):
 opens=[(s-.79,s+.79,y,y+hh)for s in winS for y,hh in [(1.02,2.16),(4.68,2.50)]]
 wall_plane(annex0,annex1,'side',sgn,opens,roof)
 # relief cream pilasters at each wall end and between bays
 for s in [annex0+.1,(winS[0]+winS[1])/2,annex1-.08]:
  block(s,sgn*(tw+.11),roof/2,.48,.34,roof,2)
  for h in [.2,.68,3.55,4.05,7.45,roof-.1]:block(s,sgn*(tw+.16),h,.67,.43,.15,2)
 for h in [.22,.60,3.63,4.0,roof-.38,roof-.14]:block((annex0+annex1)/2,sgn*(tw+.06),h,annex1-annex0,.19,.15,2)
 # semicircular crowning arch profiles on upper opening centers
 for s in winS:
  arch(lambda z,h,d:local(s+z,sgn*(tw+.15+d),h),2.05,roof-.62,roof+.54,2,.135)
  arch(lambda z,h,d:local(s+z,sgn*(tw+.27+d),h),1.72,roof-.60,roof+.38,2,.075)
  # lower panel blocks above openings
  block(s,sgn*(tw+.05),7.52,1.78,.20,.56,2)
  # wall lanterns
  for ds in [-1.02,1.02]:block(s+ds,sgn*(tw+.27),5.42,.15,.16,.34,5);block(s+ds,sgn*(tw+.36),5.42,.10,.05,.22,8)
 # iron roof edge
 for s in np.linspace(annex0,annex1,30):tube(local(s,sgn*tw,roof),local(s,sgn*tw,roof+.75),.019,5)
 tube(local(annex0,sgn*tw,roof+.75),local(annex1,sgn*tw,roof+.75),.027,5)
 for s in np.linspace(annex0+.5,annex1-.5,10):
  for sg in [-1,1]:
   a=np.linspace(-np.pi*.5,np.pi*1.6,20)
   # compact actual circular iron scroll repeat
   pt=[local(s+sg*(.14+.16*np.cos(x)),sgn*tw,roof+.36+.16*np.sin(x))for x in a]
   for pa,pb in zip(pt[:-1],pt[1:]):tube(pa,pb,.012,5,5)
# roof and south wall, upper window. South porch observed with front arched entry offset.
wall_plane(-tw,tw,'end',1,[(-.9,.9,4.65,7.15)],roof)
block((annex0+annex1)/2,0,roof-.12,annex1-annex0,2*tw,.24,9)
# End wall same reference tower/annex façade. Porch projects from south wall.
porchT=float(np.dot(np.array(measure['southDoorSill']['xyz'])[[0,2]]-C,E));pw=2.15;ph=4.12
for sg in [-1,1]:
 block((annex1+end)/2,porchT+sg*pw/2,ph/2,end-annex1,.19,ph,0)
 for h in np.arange(.40,ph-.25,.60):block((annex1+end)/2,porchT+sg*(pw/2+.10),h,end-annex1,.06,.27,1)
# south front arch - solid strips beside true opening
archW=1.24;archTop=Y['southArchApex'];spring=archTop-archW/2
for sg in [-1,1]:
 block(end,porchT+sg*(pw+archW)/4,ph/2,.16,(pw-archW)/2,ph,0)
 for h in np.arange(.38,ph-.25,.60):block(end+.09,porchT+sg*(pw+archW)/4,h,.03,(pw-archW)/2,.26,1)
for i,(a,b) in enumerate(zip(np.linspace(0,np.pi,26)[:-1],np.linspace(0,np.pi,26)[1:])):
 p0,p1=archW/2*np.cos(a),archW/2*np.cos(b);h0,h1=spring+archW/2*np.sin(a),spring+archW/2*np.sin(b)
 quad([local(end,porchT+p0,h0),local(end,porchT+p1,h1),local(end,porchT+p1,ph),local(end,porchT+p0,ph)],0)
 # arched glass segment triangular fan
 add([local(end-.14,porchT,spring),local(end-.14,porchT+p0,h0),local(end-.14,porchT+p1,h1)],[(0,1,2)],4)
quad([local(end-.14,porchT-archW/2,.15),local(end-.14,porchT+archW/2,.15),local(end-.14,porchT+archW/2,spring),local(end-.14,porchT-archW/2,spring)],4)
arch(lambda x,h,d:local(end+.12+d,porchT+x,h),archW,.16,archTop,2,.11)
# 2026 restored lit doorway is directly observed. Thin warm inset accent, optional material emission.
arch(lambda x,h,d:local(end+.025+d,porchT+x,h),archW-.16,.20,archTop-.09,8,.025)
block((annex1+end)/2,porchT,ph-.09,end-annex1+.22,pw+.30,.18,2)
# Tower lower round base drum and curved outer buttresses.
g=1;bal=Y['basePlatform'];drumTop=bal-2.1
rbase=2.79
for h in np.arange(0,drumTop,.60):
 ring(rbase,rbase,h,min(h+.30,drumTop),1);ring(rbase,rbase,min(h+.30,drumTop),min(h+.60,drumTop),0) if h+.30<drumTop else None
# wide mortar lines split red bands into individually jointed curved blocks
for t in np.arange(0,2*np.pi,2*np.pi/32):
 for h in np.arange(.03,drumTop,.60):
  hh=min(h+.26,drumTop)
  if hh>h+.01:tube(polar(rbase+.012,t,h),polar(rbase+.012,t,hh),.017,0,5)
# round vertical dark windows on 3 visible sides, shallow relief front arches
for a in [np.pi, np.pi/2,-np.pi/2]:
 def win(x,h,d):return local((rbase+d)*np.cos(a)-x*np.sin(a),(rbase+d)*np.sin(a)+x*np.cos(a),h)
 # dark facade insert with slightly curved reveal (not claimed actual through geometry).
 quad([win(-.61,4.10,.065),win(.61,4.10,.065),win(.61,7.14,.065),win(-.61,7.14,.065)],4)
 for h in [4.1,5.6,7.14]:tube(win(-.62,h,.10),win(.62,h,.10),.042,3)
 tube(win(0,4.1,.10),win(0,7.14,.10),.035,3)
 arch(win,1.52,4.05,7.85,2,.14)
 for sgn in [-1,1]:
  for h in [1.1,3.5,5.0,7.3]:
   tube(win(sgn*.91,h,.10),win(sgn*.91,min(h+1.2,7.9),.10),.165,2,10)
  for h in [1.,3.5,6.1,7.7]:tube(win(sgn*.91,h,.22),win(sgn*.91,h+.10,.22),.20,2,8)
for h,r0,r1 in [(drumTop,rbase,rbase+.18),(drumTop+.16,rbase+.18,rbase+.20),(drumTop+.38,rbase+.20,2.45),(bal-.70,2.45,3.26),(bal-.45,3.26,3.32)]:
 ring(r0,r1,h,h+.18,2)
ring(3.32,3.32,bal-.27,bal,2);disc(3.32,bal,2)
for a in np.arange(0,2*np.pi,2*np.pi/12):tube(polar(2.65,a,bal-.7),polar(3.19,a,bal-.24),.13,2,8)
for i,a in enumerate(np.linspace(0,2*np.pi,80,endpoint=False)):
 b=a+2*np.pi/80
 tube(polar(3.27,a,bal),polar(3.27,a,bal+1.12),.016,5,6);tube(polar(3.27,a,bal+1.12),polar(3.27,b,bal+1.12),.025,5,6);tube(polar(3.27,a,bal+.57),polar(3.27,b,bal+.57),.012,5,6)
# exterior spiral service stair between annex roof and balcony, observed 2024
st_y=roof;N=22;sa=-.30;span=math.pi*1.50;stC=np.array([3.18,0.1])
def sp(r,a,h):return local(stC[0]+r*np.cos(a),stC[1]+r*np.sin(a),h)
for i in range(N):
 a=sa+span*i/N;b=sa+span*(i+1)/N;h=st_y+(bal-st_y)*(i+1)/N
 quad([sp(.36,a,h),sp(1.04,a,h),sp(1.04,b,h),sp(.36,b,h)],5)
 tube(sp(1.04,a,h),sp(1.04,a,h+.95),.018,5);tube(sp(1.04,a,h+.95),sp(1.04,b,h+.95+(bal-st_y)/N),.022,5)
tube(sp(.27,0,st_y),sp(.27,0,bal),.09,5,12)
# main tapered pale shaft and exactly 3 red bands using recovered heights
g=2;crown=Y['crown'];bands=[Y['lowerBand'],Y['middleBand'],Y['upperBand']]
def radius(h):return 1.42-.42*(h-bal)/(crown-bal)
cuts=sorted([bal,crown-1.60]+[x for h in bands for x in (h-.23,h+.23)])
for a,b in zip(cuts[:-1],cuts[1:]):
 m=6 if any(abs((a+b)/2-h)<.24 for h in bands)else 7
 ring(radius(a),radius(b),a,b,m)
# four narrow window slots at each band, red-brown projecting surrounds visible from both banks
for h in bands:
 for a in [0,np.pi/2,np.pi,3*np.pi/2]:
  p=polar(radius(h)+.03,a,h);u=unit(polar(1,a+np.pi/2,h)-local(0,0,h))
  n0=unit(polar(1,a,h)-local(0,0,h));box(p,u*.17,[0,.33,0],n0*.035,6)
  box(p+n0*.05,u*.091,[0,.105,0],n0*.016,4)
# corbelled red crown and small open upper platform, not a fabricated closed lantern.
for a,b,r0,r1,m in [(crown-1.6,crown-1.22,1.0,1.15,7),(crown-1.22,crown-.90,1.15,1.32,6),(crown-.90,crown-.70,1.32,1.43,6),(crown-.70,crown-.48,1.43,1.47,2),(crown-.48,crown-.22,1.47,1.49,6),(crown-.22,crown,1.49,1.50,2)]:ring(r0,r1,a,b,m)
disc(1.5,crown,2)
for a in np.arange(0,2*np.pi,2*np.pi/18):tube(polar(1.02,a,crown-1.55),polar(1.29,a,crown-.92),.08,2,8)
for a in np.arange(0,2*np.pi,2*np.pi/36):
 b=a+2*np.pi/36;tube(polar(1.45,a,crown),polar(1.45,a,crown+.75),.018,5,6);tube(polar(1.45,a,crown+.75),polar(1.45,b,crown+.75),.023,5,6)
# black open maritime signal framework, current post-renovation observation.
tip=Y['mastTip'];cross=Y['crossbar']
tube(local(0,0,crown),local(0,0,tip-.25),.105,5,12)
tube(local(0,0,tip-.65),local(0,0,tip),.034,5,8)
# two lateral cross arms from current source silhouette, different orientations
tube(local(-2.1,0,cross),local(2.1,0,cross),.055,5)
tube(local(0,-1.52,cross+.08),local(0,1.52,cross+.08),.045,5)
for s in [-1,1]:
 tube(local(s*2.1,0,cross),local(0,0,tip-.65),.018,5,5)
 tube(local(0,s*1.52,cross),local(0,0,tip-.65),.016,5,5)
 tube(local(s*2.1,0,cross),local(0,0,cross-2.3),.017,5,5)
# ladder/side semaphore frame and narrow little top vane
for t in [.30,.54]:tube(local(0,t,crown),local(0,t,cross+.5),.025,5)
for h in np.arange(crown+.3,cross+.4,.30):tube(local(0,.3,h),local(0,.54,h),.018,5,5)
tube(local(0,-1.78,crown+5.6),local(0,0,crown+5.6),.037,5)
tube(local(0,-1.78,crown+5.6),local(0,0,crown+3.85),.016,5,5)
tube(local(-.45,0,tip-.24),local(.45,0,tip-.24),.025,5)
# test all finite geometry and actual signal center consistency
v=np.array(V,'f4');f=np.array(Fa,'i4');m=np.array(M,'i2');groups=np.array(grp,'i2');areas=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
assert np.isfinite(v).all() and areas.min()>1e-7
assert abs(max(v[:,1])-measure['mastTip']['xyz'][1])<.2
np.savez_compressed(D/'gutzlaff-signal-mesh.npz',vertices=v,triangles=f,material_ids=m,group_ids=groups)
rep=dict(status='source-informed physical exterior candidate; no actual downstream render or survey',osmWayToReplace='440730276',mapFootprintXZ=mapFootprint.tolist(),mapOverallLengthWidthM=[float(np.linalg.norm(mapFootprint[2]-mapFootprint[1])),float(np.linalg.norm(mapFootprint[1]-mapFootprint[0]))],axisXZ=C.tolist(),streetGradeApproxY=G,measuredFeatures=measure,localHeightM=Y,
 towerCrownHeightM=crown,mastTopHeightM=tip,sourceNominalTowerHeightM=36.8,sourceNominalTotalM=49.8,
 annex={'observedSouthDoorProjectedLengthM':end,'estimatedWallWidthM':2*tw,'roofHeightEstimateM':roof,'actualFaçadeNotes':'two full-height upper windows, cream pilasters, red/cream bands, arch crest and south porch. Other elevations and exact profiles inferred.'},
 counts={'vertices':len(v),'triangles':len(f),'minTriangleDoubleAreaM2':float(areas.min())},materialNames=mat,
 evidence=[{'url':'https://www.ccphistory.org.cn/shds/shhm/content/cd3b2386-e4fd-4709-b69b-a0dab039eb45.html','supports':'36.8m tower, approx 49.8m total'},
 {'url':'https://www.meet-in-shanghai.net/cn/shanghai-cultural-relics-protection-unit/bund-signal-station-264644/','supports':'red and gray bands, curved buttress piers, semicircular arches over cornice'},
 {'url':'https://www1.meet-in-shanghai.net/en/news/the-bunds-first-note-sounds-again-gutzlaff-signal-tower-reopens-to-the-public-813052/','supports':'2026 reopening; physical exterior history'},
 {'url':'https://commons.wikimedia.org/wiki/File:Shanghai,_30_June_2024_(163).jpg','credit':'メイド理世 CC BY-SA4','supports':'landward two-bay façade, stepped ornate concrete bands, spiral stair, iron balcony'},
 {'url':'https://commons.wikimedia.org/wiki/File:Gutzlaff_Signal_Tower.jpg','credit':'钉钉 CC BY-SA4','supports':'2022 complete tower silhouette, open signal mast and three red bands'},
 {'source':'November2026 calibrated training captures 55,58,62,65,68,69','supports':'tower shaft heights and axis; actual restored illuminated south doorway in source; triangulated manual points not survey nor independent holdouts'}],
 limitations=['Base street height inferred from door sill, not surveyed grade. Exact 3D façade detail, frame dimensions, annex projection and lantern/mast shape estimated from silhouette/photos.',
 'OSM footprint is approximate prior. Measured shaft is north of bounding-box center. Geometry has no interior and no verified walking access.',
 'Input source imagery is not embedded. This candidate is not a final accepted photorealistic reconstruction. Leave-one-out tests reuse same camera network.'])
# Common vertical axis validation on five marks; compare OSM footprint centroid
# not as a held-out test but to quantify geometric error of generic extrusion.
axisTests={}
for label,axis in [('legacyFootprintCentroid',np.mean(mapFootprint,axis=0)),('measuredCommonAxis',C)]:
 errors=[]
 for name in ['mastTip','crown','upperBand','middleBand','lowerBand']:
  y=measure[name]['xyz'][1]
  for i,x,z in tracks[name]:
   errors.append(float(np.linalg.norm(project(i,np.array([axis[0],y,axis[1]]))-[x,z])))
 axisTests[label]={'medianPx':float(np.median(errors)),'maxPx':max(errors),'marks':len(errors)}
rep['commonAxisTrainingProjectionTest']=axisTests
assert axisTests['measuredCommonAxis']['medianPx']<3
(D/'gutzlaff-signal-public.json').write_text(json.dumps(rep,indent=2));print({k:rep[k]for k in ('axisXZ','streetGradeApproxY','towerCrownHeightM','mastTopHeightM','counts')})
