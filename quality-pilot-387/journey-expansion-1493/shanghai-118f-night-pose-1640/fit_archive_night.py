"""Archived 2019 118F night camera: fixed 50mm, physical ring-constrained
position and 3 training picks. Tests withheld sphere/memorial point and
independent mapped convention dome arcs; no source image projection.
Run from workspace with numpy scipy PIL. Source-derived overlay private.
"""
import numpy as np,json,math,hashlib,xml.etree.ElementTree as ET
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;J=D.parent;P=J.parent
SOURCE=J/'shanghai-118f-fixture-materials-candidate/reference-private/deck-interior-alt.jpg'
a=np.load(J/'shanghai-118f-single-skin-candidate/shanghai-118f-nav-candidate.npz')
inner=a['inner_boundary'];outer=a['outer_boundary'];N=len(outer);Y=float(a['walk_floor_y'])+1.65
T=json.load(open(J/'pearl-tower-physical-1546/pearl-tower-1546-public.json'));px,pz=T['axisXZ'];base=T['baseYAssumed']
M=json.load(open(P/'north-context-1016/memorial-1078/geometry-1078-private.json'))['parameters'];mx,mz=M['centerX'],M['centerZ']
# Manual source picks frozen before fitting, on a 1500x1000 rescale of 6720x4480.
names=['Pearl lower-sphere center','Pearl main-sphere center','Memorial tip','Pearl top-sphere center','Memorial pylon base']
X=np.array([[px,base+93,pz],[px,base+272.5,pz],[mx,M['topY'],mz],[px,base+342,pz],[mx,M['baseY'],mz]])
uv=np.array([[906,649],[920,263],[367,244],[927,107],[370,316.]])
F=1500*50/36
def xyz(p):
 idx,alpha=p[:2];i=int(np.floor(idx));j=(i+1)%N;f=idx-i;i%=N
 A=outer[i]*(1-f)+outer[j]*f;B=inner[i]*(1-f)+inner[j]*f;c=A*(1-alpha)+B*alpha
 return np.array([c[0],Y,c[1]])
def rot(p):
 h,pi,ro=np.radians(p[2:5]);r=np.array([np.cos(h),0,np.sin(h)])
 f=np.array([np.sin(h)*np.cos(pi),np.sin(pi),-np.cos(h)*np.cos(pi)])
 u=np.cross(r,f);r1=r*np.cos(ro)+u*np.sin(ro);u1=u*np.cos(ro)-r*np.sin(ro)
 return np.array([r1,-u1,f])
def project(q,p):
 B=(q-xyz(p))@rot(p).T;return B[:,:2]/B[:,2,None]*F+[750,500]
def resid(p):return (project(X[:3],p)-uv[:3]).ravel()
sol=[]
for i in range(N):
 p=least_squares(resid,[i,.15,310,-23,0],bounds=([-1,.02,300,-35,-7],[N+1,.95,335,-10,7]),max_nfev=160)
 sol.append((p.cost,p.x))
cost,p=min(sol,key=lambda x:x[0]);Pp=project(X,p)
err=np.linalg.norm(Pp-uv,axis=1)
rows=[dict(name=k,role='fit' if i<3 else 'withheld',worldXYZ=X[i].tolist(),imageXY=uv[i].tolist(),predictedXY=Pp[i].tolist(),errorPx=float(err[i])) for i,k in enumerate(names)]
# Independent dome plan positions: circle fit to OSM footprint arc geometry,
# no photograph coordinate used. Height range 20..50m world Y is deliberately
# broad because actual dome center elevation is not verified.
O=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];r=ET.parse(J/'map/journey-corridor.osm').getroot();n={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};w=r.find("way[@id='40778072']")
q=np.array([n[t.get('ref')]for t in w.findall('nd')]);q=(q-[O['lon'],O['lat']])*[O['metersPerDegLon'],-O['metersPerDegLat']]
domes=[]
for A,mark,key in [(q[25:36],np.array([331.,590.]),'west dome'),(q[3:20],np.array([558.,569.]),'east dome')]:
 C=np.linalg.lstsq(np.c_[2*A,np.ones(len(A))],np.sum(A*A,axis=1),rcond=None)[0][:2]
 rr=np.linalg.norm(A-C,axis=1);H=np.arange(20,50.001,.1);evalp=project(np.column_stack([np.full(len(H),C[0]),H,np.full(len(H),C[1])]),p)
 # Accuracy of x projection measured as interval distance; y only in range.
 e=float(max(0,evalp[:,0].min()-mark[0],mark[0]-evalp[:,0].max()))
 domes.append(dict(name=key,mapWay='40778072',sourceArcPoints=len(A),circleCenterXZ=C.tolist(),circleRadiusM=float(rr.mean()),circleRadialRMSM=float(np.std(rr)),role='independent object withheld',imageXY=mark.tolist(),projectedXRange=evalp[:,0][[0,-1]].tolist(),projectedYRange=evalp[:,1][[0,-1]].tolist(),horizontalIntervalErrorPx=e,verticalWithinBroadUnverifiedHeightInterval=bool(evalp[:,1].min()<=mark[1]<=evalp[:,1].max())))
# IFC top outlines: actual base footprint and known height, not as-built roof
# corners. Report only approximate center mismatch, never fit camera to them.
IF=json.load(open(J/'ifc-night-facades-1556/ifc-night-1556-public.json'));ifc=[]
for t,mark in zip(IF['towers'],[[474,763],[862,781]]):
 A=np.array(t['footprintXZ']);B=np.column_stack([A[:,0],np.full(len(A),-3.43+t['knownHeightM']),A[:,1]]);Q=project(B,p);m=project(B.mean(0)[None,:],p)[0]
 ifc.append(dict(mapWay=t['mapWay'],heightM=t['knownHeightM'],role='independent approximate roof centroid (not precise correspondence)',observedRoofCenterXY=mark,predictedFootprintCentroidXY=m.tolist(),approxCenterErrorPx=float(np.linalg.norm(np.array(mark)-m)),projectedRoofOutlineXY=Q.tolist()))
# Direct ray aperture check on both assumed inner core and glazing boundaries.
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def rayhits(c,d,A):
 out=[]
 for i,(a,b) in enumerate(zip(A,np.roll(A,-1,axis=0))):
  e=b-a;den=cross(d,e)
  if abs(den)<1e-9:continue
  tt=cross(a-c,e)/den;u=cross(a-c,d)/den
  if tt>1e-7 and 0<=u<=1:out.append((tt,i,u))
 return sorted(out)
C=xyz(p);R=rot(p);checks=[]
for i,k in enumerate(names[:2]+[names[3]]):
 idx=[0,1,3][i];d=X[idx]-C
 out=rayhits(C[[0,2]],d[[0,2]],outer);inn=rayhits(C[[0,2]],d[[0,2]],inner)
 if out:
  tt,j,u=out[0];yy=C[1]+tt*d[1];near=min(u,1-u)*np.linalg.norm(outer[(j+1)%N]-outer[j]);checks.append(dict(target=k,outerPanel=int(j),distanceAlongRayM=float(tt*np.linalg.norm(d)),windowHeightAboveFloorM=float(yy-a['walk_floor_y']),nearMullionCenterM=float(near),coreBeforeGlazing=bool(inn and inn[0][0]<tt),possibleClearAperture=bool((not inn or inn[0][0]>tt) and .2<yy-a['walk_floor_y']<4.25 and near>.045)))
# Stats from actual original dimensions (polygons scale from 1500x1000).
# Historic photographed sRGB under long exposure, NOT absolute radiance.
im=Image.open(SOURCE).convert('RGB');W,H=im.size
regions={
'pearl_main_blue_globe':[(889,224),(936,219),(961,244),(967,272),(952,294),(891,298),(875,277),(873,249)],
'pearl_lower_blue_globe':[(883,631),(942,630),(953,651),(938,679),(881,677),(865,659)],
'pearl_magenta_shaft_upper':[(896,326),(932,326),(928,409),(894,408)],
'pearl_warm_shaft_lower':[(884,505),(925,504),(924,595),(882,594)],
'pearl_small_blue_globe':[(913,94),(941,94),(941,113),(912,113)],
'monument_red':[(361,252),(368,246),(378,308),(363,311)],
'convention_cyan_dome':[(526,562),(549,552),(575,557),(586,575),(571,587),(536,586)],
'convention_white_facade':[(338,623),(585,648),(581,689),(338,665)],
'ifc_left_horizontal_banded_facade':[(393,842),(558,818),(566,979),(411,998)],
'ifc_right_horizontal_banded_facade':[(770,876),(939,848),(940,995),(782,995)],
'ifc_left_dark_roof':[(430,740),(513,737),(552,745),(526,771),(460,792),(402,767)],
'ifc_right_dark_roof':[(833,735),(895,728),(925,756),(906,789),(838,818),(779,777)],
'near_white_vertical_grid_facade':[(185,745),(246,750),(296,732),(307,844),(269,883),(206,866)],
'dark_river':[(477,356),(785,353),(783,466),(634,497),(470,480)],
'river_blue_reflection':[(1187,370),(1280,372),(1300,494),(1183,495)],
'far_warm_city':[(5,45),(297,46),(282,126),(6,134)],
'far_dark_city':[(1050,8),(1415,8),(1410,146),(1055,136)],
'far_warm_river_edge':[(487,254),(599,253),(670,290),(603,309),(491,297)],
'near_road':[(638,620),(651,620),(707,925),(688,942)]
}
stats={}
for k,poly in regions.items():
 XY=np.array(poly)*[W/1500,H/1000];lo=np.floor(XY.min(0)).astype(int);hi=np.ceil(XY.max(0)).astype(int)
 cr=im.crop((*lo,*hi));mask=Image.new('1',cr.size,0);ImageDraw.Draw(mask).polygon([tuple(a-lo)for a in XY],fill=1);A=np.asarray(cr,dtype=np.float32)[np.asarray(mask)]/255.;lum=A@[.2126,.7152,.0722];bright=A[lum>.25]
 stats[k]=dict(polygonNormalized=(np.array(poly)/[1500,1000]).tolist(),pixels=len(A),medianSRGB=np.median(A,0).tolist(),medianLuminance=float(np.median(lum)),p75=float(np.quantile(lum,.75)),p95=float(np.quantile(lum,.95)),brightFractionAbove025=float(np.mean(lum>.25)),brightFractionAbove06=float(np.mean(lum>.6)),brightRGBMedian=np.median(bright,0).tolist() if len(bright)else None)
# Normalized light targets only; no per-pixel masks or textures saved.
# Source fit overlay is for owner-only inspection, never source textures.
im=im.resize((1500,1000));draw=ImageDraw.Draw(im)
for row in rows:
 x,y=row['imageXY'];u,v=row['predictedXY'];color='#58ffb5' if row['role']=='fit' else '#ffce45';draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=3);draw.line([(u-5,v),(u+5,v)],fill='white',width=2);draw.line([(u,v-5),(u,v+5)],fill='white',width=2);draw.line([(x,y),(u,v)],fill=color,width=2)
for row in domes:
 x,y=row['imageXY'];draw.ellipse((x-6,y-6,x+6,y+6),outline='#ffce45',width=3);a,b=row['projectedXRange'];c,d=row['projectedYRange'];draw.line([(a,c),(b,d)],fill='white',width=2)
for row in ifc:draw.line([tuple(z)for z in row['projectedRoofOutlineXY']]+[tuple(row['projectedRoofOutlineXY'][0])],fill='#73c8ff',width=2)
im.save(D/'heldout-overlay-private.jpg',quality=94)
# Blender world conversion maps original X,Y,Z to x,-z,y.
A=np.array([[1,0,0],[0,0,-1],[0,1,0]])
B=A@np.column_stack([R[0],-R[1],-R[2]])
report=dict(status='archival single-view constrained calibration; physical candidate not actual render',
 source={'file':'View from the Shanghai Tower observatory deck.jpg','author':'Chatterjee.kaushik','license':'CC BY-SA 4.0','sourcePage':'https://commons.wikimedia.org/wiki/File:View_from_the_Shanghai_Tower_observatory_deck.jpg','date':'2019-09-24','sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'fullResolution':[W,H],'camera':'Canon 5D Mark IV 50 mm full frame, 10s f/16 ISO100'},
 calibration={'imageScale':[1500,1000],'fixedFocalLengthMm':50.,'horizontalFovDeg':float(np.degrees(2*np.arctan(36/100))),'cameraWorldXYZ':C.tolist(),'forwardWorld':R[2].tolist(),'rightWorld':R[0].tolist(),'upWorld':(-R[1]).tolist(),'worldToCVRows':R.tolist(),'blenderCameraRotationMatrix':B.tolist(),'panelContinuousIndex':float(p[0]),'ringInteriorFraction':float(p[1]),'assumedEyeHeightM':1.65,'headingDeg':float(p[2]),'pitchDeg':float(p[3]),'rollDeg':float(p[4]),'fitMedianErrorPx':float(np.median(err[:3])),'heldoutMedianErrorPx':float(np.median(err[3:])), 'fitCost':float(cost)},
 fits=rows,independentDomeHoldouts=domes,independentIFCApproxRoofComparison=ifc,apertureChecks=checks,regionStatistics=stats,
 limits=['Single-view historical 2019 camera pose, source EXIF fixed focal length, three training picks from two objects plus independent withheld dome plan position checks. No surveyed camera center or exact floor geometry. Position fit at allowed near-glass limit; exact camera position not uniquely recovered.','Pearl heights and memorial fit are approximate project geometry. Independent roof domes only check approximate lateral location because height unverified; IFC top outlines exposed residual registration/geometry errors.','Archived picture is tight elevated view, not a wide interior shot. For faithful comparison use 3:2 aspect and 50mm lens, not 76° wide camera. No actual scene or photometric calibration rendered.','Exposure/tonemapping makes RGB stats relative only; lighting programs, window positions, reflections, weather and nighttime traffic not current measurements. No source image or mask projected onto model.'])
json.dump(report,open(D/'archive-camera-light-targets-public.json','w'),indent=2)
print(json.dumps({'calibration':report['calibration'],'domes':domes,'ifcErrors':[x['approxCenterErrorPx'] for x in ifc],'aperture':checks,'statistics':{k:{x:round(v[x],3) for x in ['medianLuminance','p95','brightFractionAbove025']} for k,v in stats.items()}},indent=2))
