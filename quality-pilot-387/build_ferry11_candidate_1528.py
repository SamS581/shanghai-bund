"""Independent virtual geometry of Shanghai Ferry No.11 (not shipbuilding
CAD). Published length/beam/depth/draft and passenger circulation; actual
reference observed supplier exterior and city/operator facts, not copied
photographs. Interior layout and boarding arrangement are inferred."""
import numpy as np,json,math
from pathlib import Path
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ferry11-physical-1528';D.mkdir(exist_ok=True)
V=[];F=[];M=[]
def mesh(v,f,m):
 k=len(V);V.extend(v);F.extend([tuple(k+i for i in q)for q in f]);M.extend(m if isinstance(m,list)else [m]*len(f))
def box(c,x,y,z,m):
 c=np.array(c);p=[tuple(c+np.array([a*x/2,b*y/2,d*z/2]))for a,b,d in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 mesh(p,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
# Material slots red-orange hull, white aluminum, black bumper, tinted
# glass, white rails, gray non-slip deck, orange seats, gray upholstery,
# blue-green waterline paint, stainless, warm fixture, wall/offwhite.
N=160;a=np.arange(N)*2*np.pi/N
def ring_outline(L,B,x0=0):
 # rounded rectangle/hull from independent superellipse, not a survey.
 x=x0+L/2*np.sign(np.cos(a))*np.abs(np.cos(a))**.62
 z=B/2*np.sign(np.sin(a))*np.abs(np.sin(a))**.78
 return x,z
def shell(levels,mats,caps=True):
 p=[]
 for y,L,B,x0 in levels:
  x,z=ring_outline(L,B,x0);p.extend(np.stack([x,np.full_like(x,y),z],1).tolist())
 f=[];mi=[]
 for j in range(len(levels)-1):
  for i in range(N):
   k=(i+1)%N;f.append((j*N+i,j*N+k,(j+1)*N+k,(j+1)*N+i));mi.append(mats[j])
 # cap lower and upper with fan triangles, solid hull and deck.
 if caps:
  p.extend([[levels[0][3],levels[0][0],0],[levels[-1][3],levels[-1][0],0]])
  for i in range(N):
   j=(i+1)%N;f.extend([(len(p)-2,j,i),(len(p)-1,(len(levels)-1)*N+i,(len(levels)-1)*N+j)]);mi.extend([mats[0],5])
 mesh(p,f,mi)
shell([(-1.6,22.8,7.9,0),(-1.2,25.4,9.5,0),(-.3,26.5,10.45,0),(.12,26.95,10.58,0),(.67,27,10.6,0),(.8,27,10.6,0)],[8,0,0,2,0])
shell([(.66,26.9,10.6,0),(.79,27,10.6,0),(.84,26.8,10.55,0)],[2,1])
# Upper deck perimeter ring; cabin roof separate. Cut floor stair opening
# on aft interior by using joined slab rectangles rather than opaque slab.
for xa,xb,za,zb in [(-10.95,5.4,-4.65,4.65),(9.2,11.8,-4.65,4.65),(5.4,9.2,-4.65,-2.7),(5.4,9.2,-1.0,4.65)]:box(((xa+xb)/2,3.22,(za+zb)/2),xb-xa,.24,zb-za,5)
# Narrow orange stripe wraps the upper deck edge (observed).
shell([(3.07,22.2,10.2,1.2),(3.18,22.2,10.2,1.2),(3.28,22.,10.1,1.2)],[0,1],False)
# Wall sections use curved-corner window cutouts and thin glazed solids.
def rounded_window(cx,cy,w,h,z,depth,mat):
 rad=min(w,h)*.32;v=[]
 for k in range(4):
  x0=cx+(w/2-rad)*(1 if k in (0,3)else -1);y0=cy+(h/2-rad)*(1 if k in(0,1)else -1)
  start=k*math.pi/2
  for t in np.linspace(start,start+math.pi/2,9,endpoint=False):v.append((x0+rad*math.cos(t),y0+rad*math.sin(t),z))
 # The 36 point perimeter wraps clockwise/CCW. A closed thin glass slab.
 n=len(v);p=v+[(x,y,z+depth)for x,y,z in v];p.extend([(cx,cy,z),(cx,cy,z+depth)]);f=[]
 for i in range(n):
  j=(i+1)%n;f.extend([(i,j,j+n,i+n),(2*n,j,i),(2*n+1,i+n,j+n)])
 mesh(p,f,mat)
def sidewall(xlo,xhi,ylo,yhi,z,side,windows,m=1):
 # Window holes bounded by true 3D trim, not an opaque wall with decal.
 # Rounded windows have small solid corner fill; square structural cutout.
 xp=xlo
 for cx,cy,w,h in windows:
  nu=cx-w/2;nv=cx+w/2
  if nu>xp:box(((xp+nu)/2,(ylo+yhi)/2,z),nu-xp,yhi-ylo,.13,m)
  box((cx,(ylo+cy-h/2)/2,z),w,cy-h/2-ylo,.13,m)
  box((cx,(cy+h/2+yhi)/2,z),w,yhi-cy-h/2,.13,m)
  rounded_window(cx,cy,w,h,z-.045*side,.09*side,3)
  # Frame as thin bars; corner rounding approximated by glass geometry.
  for xx in [nu,nv]:box((xx,cy,z),.055,h+.12,.18,9)
  for yy in [cy-h/2,cy+h/2]:box((cx,yy,z),w+.10,.055,.18,9)
  xp=nv
 if xp<xhi:box(((xp+xhi)/2,(ylo+yhi)/2,z),xhi-xp,yhi-ylo,.13,m)
lower=[(-8.2,2.02,2.9,1.30),(-4.6,2.02,2.90,1.30),(-.9,2.02,3.0,1.30),(2.75,2.02,2.9,1.30),(6.35,2.02,2.8,1.30),(9.1,2.02,1.85,1.30)]
upper=[(-4.65,4.53,5.2,1.38),(1.4,4.53,5.5,1.38),(7.2,4.53,4.2,1.38)]
for side in [-1,1]:
 sidewall(-10.2,10.4,.86,3.12,side*4.1,side,lower)
 sidewall(-7.7,10.1,3.37,5.76,side*3.42,side,upper)
 # Wrap round the bow wheelhouse with glazed front and side windows.
 sidewall(-10.6,-7.7,3.37,5.76,side*3.42,side,[(-9.15,4.65,2.25,1.55)])
# Forward cabin and aft open boarding door both decks. Actual berth
# side/door dimensions unverified. End wall sections leave pass-through.
for level,width in [(1.99,8.2),(4.55,6.84)]:
 ylo=level-1.12;yhi=level+1.12
 # forward casing glass centered, aft wall sides with 1.8m doorway.
 box((-10.2,level-0.7,0),.16,.8,width,1)
 box((-10.2,level+.39,0),.14,1.36,width,3)
 for zz in [-1,1]:box((10.1,level,zz*(width+1.8)/4),.13,2.24,(width-1.8)/2,1)
# Roof and skylights (physical surface, not opaque photo). 2 rectangular
# glazing openings in roof by split slabs.
box((1.15,5.83,-2.85),18.1,.17,1.4,1);box((1.15,5.83,2.85),18.1,.17,1.4,1)
for xx in [-5.5,7.7]:box((xx,5.83,0),5.0,.17,4.3,1)
box((1.1,5.87,0),8.2,.09,4.2,3)
# Wheelhouse bridge forward above main level; mast geometry inferred.
box((-9.0,5.86,0),4.0,.20,7.0,1);box((-8.8,6.5,0),.15,1.22,1.1,1)
box((-8.7,7.15,0),.12,.12,2.7,0);box((-8.7,7.52,0),.075,.65,.075,9)
# Railings around upper and lower open decks, approximate actual rail
# position and slender white horizontal bars. Leave selected stern gate.
def perimeter(y,L,B,x0,boarding=False):
 x,z=ring_outline(L,B,x0)
 for i in range(N):
  j=(i+1)%N;xx=(x[i]+x[j])/2;zz=(z[i]+z[j])/2
  if boarding and xx>11.9 and abs(zz)<1.1:continue
  delta=np.array([x[j]-x[i],0,z[j]-z[i]]);L0=np.linalg.norm(delta)
  # Small nearly straight sections, oriented using endpoint vector.
  u=delta*.5;t=np.array([-delta[2],0,delta[0]])*.025/max(L0,1e-5);w=np.array([0,.023,0]);q0=np.array([xx,y,zz])
  for off in [.45,.82,1.08]:
   q=q0+[0,off,0];v=[tuple(q+i*u+j*t+k*w)for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
   mesh(v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],4)
  if i%4==0:box((xx,y+.56,zz),.055,1.12,.055,4)
perimeter(3.34,21.7,9.75,1.1);perimeter(.85,26.4,10.25,0,True)
# Warm seats, lower exhibition floor and upper saloon. Floor layout not
# verified; preserve 1.4m+ central aisle. No copied display artwork.
for side in [-1,1]:
 for x in np.linspace(-6,7.2,7):
  z=side*2.4;box((x,3.58,z),1.45,.43,.72,11);box((x,3.84,z),1.5,.19,.77,6);box((x,4.16,z+side*.32),1.5,.72,.14,6)
  box((x,4.02,z+side*.34),1.55,.14,.25,11)
 for x in [-6.5,-3.5,1.,4.5,7.2]:
  z=side*3.1;box((x,1.05,z),2.1,.36,.70,11);box((x,1.26,z),2.1,.17,.73,7)
# Interior stair candidate, visible but not certified to actual vessel.
for k in range(13):
 x=5.9+k*.23;y=.87+2.48*(k+1)/13;box((x,y-.08,-1.9),.23,.16,1.18,5)
# Boarding route samples: aft lower deck along center aisle; upper
# exterior circulation ring separate, stair access unverified.
n0=[[-12.5,.84,0.],[-10.5,.84,0.],[0,.84,0.],[10.2,.84,0.],[12.5,.84,0.]]
nav={'lowerMainCandidate':n0,'upperPerimeterCandidate':[[float(x),3.34,float(z)]for x,z in zip(*ring_outline(20.8,8.5,1.0))],'clearWidthApproxM':1.35,'boardingGateAssumedAft':True,'stairActualLocationConfirmed':False,'candidateUpperStairApertureXZ':[5.4,9.2,-2.7,-1.0]}
# Padded variable face count array; clean mesh topology via Blender.
v=np.array(V,'f4');f=np.full((len(F),4),-1,'i4')
for i,q in enumerate(F):f[i,:len(q)]=q
np.savez_compressed(D/'ferry11-1528-mesh.npz',V=v,F=f,M=np.array(M,'i2'))
# Actual OSM route is a map polyline; speed and route compatibility
# source verified; no GPS sailing track or timetable guarantee.
g=json.load(open(P/'journey-map-plan-1493-public.json'));route=g['ferryServices'][0];routePts=np.array(route['mappedWays'][0]['polylineXZ']);L=np.linalg.norm(np.diff(routePts,axis=0),axis=1).sum();vms=7.6*.514444
rep={'identity':'Shanghai Ferry No.11/No.12 documented weekday daytime Dongjin variant; No.11 dimensions used','lengthM':27,'beamM':10.6,'depthM':2.4,'draftM':1.6,'publishedMaxPassengers':250,'publishedServiceSpeedKnots':7.6,'mappedDongjinLengthM':float(L),'idealMappedCruiseSeconds':float(L/vms),'operationalLimits':'2025 official Dongjin trial; contemporary 2026 report weekday 12:00–18:30 approximately 15-minute service. No guarantee of exact vessel or today schedule. Night Dongfu variant unconfirmed; do not substitute Ferry11 after dark as factual.','sources':['https://www.gzw.sh.gov.cn/shgzw_zxzx_gqdt/20250421/36fe74d810904cfdbb6a7eacd4405954.html','https://www.shobserver.cn/wx/detail.do?id=1129495','https://www.vstboatseat.com/news/china-s-first-new-energy-ferry-vessel-shangh-84982962.html','https://english.shanghai.gov.cn/en-Latest-WhatsNew/20240719/336bacb7ca134ae7993b6729faad87aa.html'],'vertices':len(v),'faces':len(F),'navCandidate':nav,'limits':'Virtual independent geometry, no ship engineering dimensions beyond published envelope. Exterior colors/layout observed; window/frame shape, stairs, cabin seating, gates/berth operations inferred. No unlicensed photo textures or copied exhibits. Needs actual render and route/berth validation.'}
(D/'ferry11-1528-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='navCandidate'},flush=True)
