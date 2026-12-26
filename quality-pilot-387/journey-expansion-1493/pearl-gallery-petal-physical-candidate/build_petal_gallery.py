"""Original physical candidate for Oriental Pearl's 259m glass annulus.
Known source shape: 24 petals, 150m circumference, repeated fan panels.
Secondary report gives glass-band width range 1.75–2.15m and full corridor
width 3.2–3.6m; infer a smooth harmonic radius profile, not a measured plan.
Retained 1546 exterior unchanged. No licensed image bytes incorporated.
"""
from pathlib import Path
import json,math,hashlib
import numpy as np
D=Path(__file__).resolve().parent;J=D.parent
T=json.loads((J/'pearl-tower-physical-1546/pearl-tower-1546-public.json').read_text())
C=np.array(T['axisXZ'],dtype='f8');Y=float(T['galleryFloorY']);NMOD=24;NSUB=3;N=NMOD*NSUB;NA=12
# The petal profile is an approximation that exactly matches the secondary
# width extrema; reported 150m circumference is interpreted as glass outer
# edge length. This might instead be a nominal gallery centerline length.
amp=.20;angles=np.arange(24000)*2*np.pi/24000
def length(R):
 r=R-amp*np.cos(NMOD*angles);dr=amp*NMOD*np.sin(NMOD*angles)
 return np.mean(np.sqrt(r*r+dr*dr))*2*np.pi
lo,hi=22.,26.
for _ in range(70):
 mid=(lo+hi)/2
 if length(mid)<150:lo=mid
 else:hi=mid
R=(lo+hi)/2
RI=R-1.95;INNER=RI-1.45
def rout(t):return R-amp*np.cos(NMOD*np.asarray(t))
def pol(r,t,h=0.):return np.array([C[0]+r*np.cos(t),Y+h,C[1]+r*np.sin(t)],dtype='f8')
def radial(t):return np.array([np.cos(t),0,np.sin(t)])
def tangent(t):return np.array([-np.sin(t),0,np.cos(t)])
M=[
dict(name='effective laminated floor glass (render approximation)',rgb=[.92,.98,.955],roughness=.032,metallic=0.,transmission=1.,ior=1.49),
dict(name='blue-gray wide metal outer sill and seams',rgb=[.26,.31,.34],roughness=.33,metallic=.68),
dict(name='gray speckled stone inner walkway (procedural)',rgb=[.40,.41,.41],roughness=.53,metallic=0.),
dict(name='slight green transparent outer wall glazing',rgb=[.92,.98,.965],roughness=.042,metallic=0.,transmission=1.,ior=1.48),
dict(name='stainless wall brackets/clamps and bolt heads',rgb=[.57,.60,.59],roughness=.27,metallic=.77),
dict(name='dark narrow continuous outer handrail',rgb=[.07,.075,.075],roughness=.38,metallic=.45),
dict(name='light gray metallic segmented soffit',rgb=[.61,.62,.61],roughness=.45,metallic=.40),
dict(name='black window frame rubber seams',rgb=[.045,.050,.052],roughness=.59,metallic=0.),
dict(name='thin brushed gray jamb and inner screen frame',rgb=[.42,.45,.46],roughness=.3,metallic=.65),
dict(name='underside radial tube supports, optional only',rgb=[.38,.39,.40],roughness=.47,metallic=.30),
dict(name='inferred inset downlight',rgb=[.88,.88,.83],roughness=.40,metallic=0.,emission=[2.2,2.1,1.8]),
dict(name='edge low-reflectance sacrificial outer joint',rgb=[.14,.17,.18],roughness=.38,metallic=.10),
]
V=[];F=[];MI=[];GR=[];group=0
def add(v,f,m):
 k=len(V);V.extend(v);ts=[]
 for face in f:
  for i in range(1,len(face)-1):ts.append((face[0],face[i],face[i+1]))
 # Normals of each closed component point outward. This avoids a
 # physically incorrect inward volume orientation for transmission glass.
 ts=np.array(ts,'i4');q=np.asarray(v,'f8');q=q-q.mean(0)
 signed=np.sum(np.einsum('ij,ij->i',q[ts[:,0]],np.cross(q[ts[:,1]],q[ts[:,2]])))/6
 assert abs(signed)>1e-12
 if signed<0:ts=ts[:,[0,2,1]]
 F.extend((ts+k).tolist());MI.extend([m]*len(ts));GR.extend([group]*len(ts))
def quad(v,m):add(v,[tuple(range(4))],m)
def box(c,u,v,w,m):
 c,u,v,w=map(np.asarray,(c,u,v,w));p=[c+a*u+b*v+d*w for a,b,d in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(p,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def cyl(a,b,r,m,n=12):
 a,b=np.asarray(a),np.asarray(b);d=b-a;d/=np.linalg.norm(d);u=np.cross(d,[1,0,0] if abs(d[0])<.8 else [0,1,0]);u/=np.linalg.norm(u);w=np.cross(d,u);t=np.arange(n)*2*np.pi/n;ar=r*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*w)
 add(np.r_[a+ar,b+ar],[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]+[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))],m)
def slab(ang,rinner,router,h,d,m):
 # closed ribbon with valid top/bottom polygon strips, not overlapping
 # separate glass pane seams. Variable outer perimeter preserved.
 ang=np.array(ang);n=len(ang);ri=np.broadcast_to(rinner,(n,));ro=np.broadcast_to(router,(n,));assert np.all(ro-ri>1e-4)
 verts=[pol(r,t,h)for t,r in zip(ang,ri)]+[pol(r,t,h)for t,r in zip(ang,ro)]+[pol(r,t,h-d)for t,r in zip(ang,ri)]+[pol(r,t,h-d)for t,r in zip(ang,ro)]
 fs=[]
 for i in range(n-1):
  j=i+1;fs.extend([(i,n+i,n+j,j),(2*n+i,2*n+j,3*n+j,3*n+i),(i,j,2*n+j,2*n+i),(n+i,3*n+i,3*n+j,n+j)])
 fs.extend([(0,2*n,3*n,n),(n-1,2*n-1,4*n-1,3*n-1)])
 add(verts,fs,m)
def vertical(ang,r0,r1,h0,h1,m):
 # closed curved vertical glazing with separate interior/exterior surfaces
 n=len(ang);r0=np.broadcast_to(r0,(n,));r1=np.broadcast_to(r1,(n,));v=[pol(r,t,h0)for t,r in zip(ang,r0)]+[pol(r,t,h1)for t,r in zip(ang,r0)]+[pol(r,t,h0)for t,r in zip(ang,r1)]+[pol(r,t,h1)for t,r in zip(ang,r1)]
 ff=[]
 for i in range(n-1):
  j=i+1;ff.extend([(i,j,n+j,n+i),(2*n+i,3*n+i,3*n+j,2*n+j),(i,2*n+i,2*n+j,j),(n+i,n+j,3*n+j,3*n+i)])
 ff.extend([(0,n,3*n,2*n),(n-1,3*n-1,4*n-1,2*n-1)])
 add(v,ff,m)
def rail(ang,rh,h,thick,m):
 for i in range(len(ang)-1):cyl(pol(rh[i],ang[i],h),pol(rh[i+1],ang[i+1],h),thick,m,10)
pitch=2*np.pi/N
# Each subpane has its own closed volume. 0.03m seam half width; narrow
# band is filled by metal strips at exactly nominal floor height.
gapAngle=.025/R
for i in range(N):
 a=i*pitch;b=(i+1)*pitch;aa=np.linspace(a+gapAngle,b-gapAngle,NA+1);full=np.linspace(a,b,NA+1)
 group=0;slab(aa,RI,rout(aa),0.,.055,0)
 # Seam width estimated, broad outer sill seen in 2009/2023. At joins
 # a and b from adjacent panes meet exactly, no double cross-panel seam.
 group=1
 t=np.linspace(a-gapAngle,a+gapAngle,5);slab(t,RI,rout(t),.0001,.070,1)
 # Outer steel sill sits partly on the floor; inner threshold is narrow,
 # dark transition seen beside stone walkway.
 slab(full,rout(full)-.105,rout(full)+.025,.014,.105,1)
 slab(full,RI-.035,RI+.025,.010,.060,11)
 group=2;slab(full,INNER,RI,0.,.08,2)
 # Outer wall clear gap 16mm on vertical frame joining edges; glazing
 # is vertical to avoid asserting unseen inclination.
 group=3;t=np.linspace(a+.008/R,b-.008/R,NA+1);vertical(t,rout(t)+.005,rout(t)+.025,.025,1.90,3)
 group=4
 # Visible dark round rail from source, exact height and tube size inferred.
 rail(full,rout(full)-.13,1.055,.034,5)
 # Slim mullion with paired clamps and circular bolt heads at two heights.
 rr=rout(a);u=radial(a);v=tangent(a)
 box(pol(rr+.011,a,.96),u*.024,[0,.935,0],v*.021,4)
 for h in [.42,1.70]:
  for k in [-1,1]:
   P=pol(rr-.027,a,h)+v*k*.085
   box(P,u*.048,[0,.033,0],v*.041,4)
   cyl(P-u*.052,P-u*.066,.016,4,12)
 cyl(pol(rr-.125,a,1.055),pol(rr+.006,a,1.055),.020,4,8)
 # Ceiling is optional. Use separate smooth major panels, rectangular
 # join strips, occasional simple recessed downlights. No fake exhibit art.
 group=5;t=full;slab(t,INNER,rout(t)+.04,2.48,.055,6)
 box(pol((INNER+rout(a))/2,a,2.42),u*((rout(a)-INNER)/2),[0,.030,0],v*.017,7)
 if i%3==1:
  P=pol(INNER+.85,(a+b)/2,2.414)
  cyl(P,P+[0,.015,0],.065,10,16)
 # The inner screens are optional from dated photo showing tall aluminum
 # jambs and glazing; actual door locations unknown, not approved as route.
 # No fully solid wall or invented functional entrance.
 group=6;t=np.linspace(a+.02/R,b-.02/R,NA+1)
 vertical(t,INNER-.04,INNER-.024,.10,2.39,3)
 box(pol(INNER-.03,a,1.245),u*.04,[0,1.145,0],v*.028,8)
 box(pol(INNER-.03,a,2.39),u*.04,[0,.022,0],v*.027,8)
 # Distinct optional replacement underframe radials at 24 measured
 # module boundary count, no duplicated retained 1546 structural supports.
 if i%NSUB==0:
  group=7
  box(pol((RI+rout(a))/2,a,-.19),u*((rout(a)-RI)/2),[0,.12,0],v*.070,9)
  cyl(pol(RI-.32,a,-.30),pol(rout(a)-.09,a,-.15),.045,9,12)
# Triangle quality tests, per-component closed where generated by slab/
# vertical/box/cylinder. Components intentionally not globally welded.
v=np.array(V,'f8');f=np.array(F,'i4');mi=np.array(MI,'i2');g=np.array(GR,'i2')
vf=v.astype('f4');da=np.linalg.norm(np.cross(vf[f[:,1]]-vf[f[:,0]],vf[f[:,2]]-vf[f[:,0]]),axis=1)
assert np.all(np.isfinite(vf)) and np.min(da)>1e-7
directed=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
einv,inv,ecount=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
esum=np.bincount(inv,np.where(directed[:,0]<directed[:,1],1.,-1.))
assert np.all(ecount==2) and np.all(esum==0)
# Reproduce optically equivalent layered stack in separate schematic.
# Inert geometry-only example shows one cross-section; NOT included in full
# mesh (extra internal air interfaces would be physically wrong for laminate).
stackT=[.017,.002,.017,.002,.017]
assert abs(sum(stackT)-.055)<1e-9
stack={'effectiveTotalAssumedThicknessM':sum(stackT),'plyCountSourceConfirmed':3,'interlayerCountSourceConfirmed':2,'schematicLayerThicknessM':stackT,'fromTop':['glass','clear adhesive','glass','clear adhesive','glass'],'film':'Thin sacrificial surface film confirmed by 2021 designer interview; thickness unknown, approximate via roughness only.','opticalChoice':'Main mesh uses single closed transmission slab, not stacked air gaps; actual material dispersion/index/thickness ungauged.'}
np.savez_compressed(D/'pearl-gallery-petal-mesh.npz',vertices=vf,triangles=f,material_ids=mi,group_ids=g)
# Continuously sampled widths, conservative walk route centers. Not an
# obstacle or actual walking certification; exact entry/exit remains unknown.
t=np.linspace(0,2*np.pi,24001);w=rout(t)-RI;tw=rout(t)-INNER
assert abs(np.min(w)-1.75)<1e-7 and abs(np.max(w)-2.15)<1e-7
assert abs(np.min(tw)-3.2)<1e-7 and abs(np.max(tw)-3.6)<1e-7
# Glass-only strip path inset 0.22m from outer sill and 0.16m from
# inner transition; nearest edges must remain clear. Absolute widths are
# geometry-derived, no actual human sweep.
navt=np.linspace(0,2*np.pi,721);rad0=RI+.16;rad1=rout(navt)-.22;nav=np.stack([C[0]+((rad0+rad1)/2)*np.cos(navt),np.full(len(navt),Y),C[1]+((rad0+rad1)/2)*np.sin(navt)],axis=1)
assert np.linalg.norm(nav[0]-nav[-1])<1e-8 and np.min(rad1-rad0)>1.37-1e-7
np.savez_compressed(D/'pearl-gallery-petal-nav-candidate.npz',theta=navt,centerXYZ=nav,innerInsetR=np.ones(len(navt))*rad0,outerInsetR=rad1)
# Real old-mesh vertical downward clearance diagnostic. Check each of 72
# pane mid-angles, three radial fractions, first downward intersection within
# 1m; compare previous 70/72 close ray outcome qualitatively. No scene rays.
A=np.load(J/'pearl-tower-physical-1546/pearl-tower-1546-mesh.npz');vv=A['V'];ff=A['F'];mm=A['M'];mask=(vv[ff][:,:,1].min(1)<Y+.006)&(vv[ff][:,:,1].max(1)>=Y-1.)
quadV=vv[ff[mask]].astype('f8');quadM=mm[mask]
tris=np.concatenate([quadV[:,[0,1,2]],quadV[:,[0,2,3]]]);tm=np.tile(quadM,2)
# barycentric projected xz; exclude nearly vertical faces.
P=tris[:,:,[0,2]];a=P[:,0];b=P[:,1]-a;c=P[:,2]-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
sel=abs(det)>1e-8;pa=a[sel];pb=b[sel];pc=c[sel];det=det[sel];tris=tris[sel];tm=tm[sel]
def firstbelow(xz):
 r=xz-pa;s=(r[:,0]*pc[:,1]-r[:,1]*pc[:,0])/det;t=(pb[:,0]*r[:,1]-pb[:,1]*r[:,0])/det
 ok=(s>=-1e-7)&(t>=-1e-7)&(s+t<=1+1e-7);y=(1-s-t)*tris[:,0,1]+s*tris[:,1,1]+t*tris[:,2,1]
 ok &= (y<=Y+.006)&(y>=Y-1.)
 if np.any(ok):
  i=np.argmax(np.where(ok,y,-1e9));return int(tm[i]),float(Y-y[i])
 return None,None
rows=[]
for i in range(N):
 a=(i+.5)*pitch
 for fraction in [.25,.5,.75]:
  point=pol(RI+fraction*(rout(a)-RI),a)
  m0,depth=firstbelow(point[[0,2]])
  rows.append({'module':i//3,'subpane':i%3,'fraction':fraction,'hitMaterialId':m0,'belowM':depth})
counts={}
for q in rows:
 key=str(q['hitMaterialId']);counts[key]=counts.get(key,0)+1
# Verify current candidate coverage from its own source-model geometry. Each
# above sample falls strictly into a glass pane, away from a seam and sill.
f0=f[g==0];v0=vf[f0];p0=v0[:,:,[0,2]];a0=p0[:,0];b0=p0[:,1]-a0;c0=p0[:,2]-a0;det0=b0[:,0]*c0[:,1]-b0[:,1]*c0[:,0];to0=(abs(det0)>1e-8)&(abs(v0[:,:,1].mean(1)-Y)<1e-4)
a0=a0[to0];b0=b0[to0];c0=c0[to0];det0=det0[to0]
count=0
for i in range(N):
 ang=(i+.5)*pitch
 for frac in [.25,.5,.75]:
  xz=pol(RI+frac*(rout(ang)-RI),ang)[[0,2]]
  q=xz-a0;ss=(q[:,0]*c0[:,1]-q[:,1]*c0[:,0])/det0;tt=(b0[:,0]*q[:,1]-b0[:,1]*q[:,0])/det0
  if np.any((ss>=-1e-5)&(tt>=-1e-5)&(ss+tt<=1+1e-5)):count+=1
assert count==N*3
sources=[
 {'type':'engineer interview','url':'https://www.archina.com/index.php?a=show&g=portal&id=2645&m=index','claim':'Designer Du Gang: 24 fan-shaped transparent modules integrated in 259m gallery.'},
 {'type':'designer interview through national broadcaster, 2021','url':'https://travel.cnr.cn/list/20210604/t20210604_525504793.shtml','claim':'Engineer Jiang Huancheng: petal plan, three laminated tempered sheets and sacrificial film.'},
 {'type':'historical public description, 2018','url':'https://m.thepaper.cn/newsDetail_forward_2275979','claim':'259m level, 150m circumference, 2.15m width, 1.9m height reported. Interpretation of exact circumference and height axes uncertain.'},
 {'type':'secondary 2017 report; not primary design drawing','url':'https://m.sohu.com/n/494883903/','claim':'Whole corridor width 3.2–3.6m, transparent portion 1.75–2.15m; total approximate 415m². Width-range used as design target, exact variable profile still inferred.'},
 {'type':'tower operator via press, 2025','url':'https://www.thepaper.cn/newsDetail_forward_31047451','claim':'Three layers of tempered glass retained at 259m.'},
 {'type':'licensed reference, actual 2023 photograph visually inspected','url':'https://commons.wikimedia.org/wiki/File:%E4%B8%9C%E6%96%B9%E6%98%8E%E7%8F%A0%E7%8E%BB%E7%92%83%E6%A0%88%E9%81%93.jpg','license':'CC BY-SA4.0','credit':'Lt2818, Sep17 2023, 9504x6336','sha256':'278596f5919c961d4cc5ce988123815fe6fe004b72005c899fc32eace0599732','claim':'Broad pale blue-gray outer sill, transparent panes, slender rail and clamps, dark floor divider; no source pixels copied.'},
 {'type':'licensed reference, actual 2009 photograph visually inspected','url':'https://commons.wikimedia.org/wiki/File:Oriental_Pearl_Tower_Observation_Deck.jpg','license':'CC BY-SA3.0','credit':'Louisa Salazar, May22 2009, 2336x3504','sha256':'fe7a55d67c244119e6abc1db1fd78771f4f0e27de78ec3313615e89d57e721d3','claim':'Floor seams, metal sill, glass and ventilation slats, curved slender handrail. Historical, not current dimensions.'},
 {'type':'additional licensed archive photo visually inspected via Commons','url':'https://commons.wikimedia.org/wiki/File:At_the_Oriental_Pearl_Tower_(3569039014).jpg','license':'CC BY2.0','credit':'Nancy Pelosi, May24 2009, 2784x1848','claim':'Adjacent gray speckled solid inner walkway, tall steel frames and curved ceiling panels, dark glass floor warning edge and circular clamps. People excluded; no source bytes saved.'}
]
groups={'0':'closed effective laminated glass floor panes','1':'floor divider, sill and threshold','2':'continuous opaque inner walkway','3':'closed outer wall panes with ventilation gaps','4':'clamps, vertical jambs, outer rail','5':'estimated soffit and inset lights (optional)','6':'dated inner framed glazing (optional, no surveyed portal)','7':'optional underframe only; disable when retaining 1546 radial support geometry to prevent duplicates'}
rep={'status':'source-informed geometry candidate only, no actual physical render or route confirmation','axisXZ':C.tolist(),'nominalHeightAboveGradeM':259,'baseGradeY':T['baseYAssumed'],'worldFloorY':Y,'coordinateFrame':'1546 world x east/y up/z south','published':{'moduleCount':NMOD,'nominalCircumferenceM':150,'nominalMaxGlassWidthM':2.15,'otherReportedHeightM':1.9,'glassPlyCount':3,'secondaryWidthRangeM':[1.75,2.15],'secondaryWholeCorridorWidthRangeM':[3.2,3.6]},'inferred':{'profile':'r(theta)=R-0.20*cos(24 theta); phase=0 chosen, not measured; circumference interpreted outer glass edge','meanOuterRadiusM':R,'outerRadiusMinMaxM':[R-amp,R+amp],'innerGlassRadiusM':RI,'innerOpaqueRadiusM':INNER,'constantOpaqueBandWidthM':1.45,'subpanesPerModule':NSUB,'glassPanes':N,'outerWallPanes':N,'wallTopInterpretationM':1.90,'estimatedWallPaneThicknessM':.020,'estimatedSoffitM':2.48,'estimatedRailHeightM':1.055,'edgeDetails':'Seams, sill, clamps and vents modeled but exact profile/spacing inferred.'},'laminate':stack,'counts':{'vertices':len(vf),'triangles':len(f),'minimumTriangleDoubleAreaM2':float(da.min()),'closedUndirectedEdges':int(len(einv)),'allEdgesHaveTwoOppositeOrientedIncidences':True,'perGroupTriangles':{str(i):int((g==i).sum())for i in range(8)}},'analyticWidthAudit':{'sampleCount':len(t),'outerArcLengthM':length(R),'glassWidthMinMaxM':[float(w.min()),float(w.max())],'overallWidthMinMaxM':[float(tw.min()),float(tw.max())],'exactModeledPlanAreaM2':float(np.pi*(np.mean(rout(angles)**2)-INNER**2)),'dimensionsAreEnvelope':'Edge trims/sills may cover small portions; not surveyed clear width. Secondary approximately 415m² area statement differs from derived whole envelope: could refer to added area, another centerline or layout. Not simultaneously assumed exact.'},'navigationCandidate':{'sampleCount':len(nav),'glassOnlyInsetWidthMinM':float(np.min(rad1-rad0)),'closedLoopResidualM':float(np.linalg.norm(nav[0]-nav[-1])),'limits':'Numerical centerline and widths only; actual route access/guards and collision remain unverified.'},'geometryRayAudit':{'modeledPaneInteriorSamples':N*3,'newGlassTopHitsAnalytic':count,'oldConcreteAndOther1546Within1M':counts,'perSample':rows,'limits':'Vertical ray-style barycentric analytic test against retained tower mesh only, not full Blender visibility, not transparent compositing nor other legacy objects.'},'groups':groups,'materials':M,'sources':sources,'integration':['Hide old 1499 gallery and prior separately-added paired clamps in candidate render; keep 1546 tower exterior unchanged. Omit group7 if retaining existing 24 radial tower supports.','If old tower shell/slab blocks new glass, retain failed evidence and design a localized source-justified aperture; do not blanket hide exterior or declare clear from analytics alone.','Select optional group6 only for local archival-style comparison; exact inner public transition not surveyed. The complete ring still has no verified access portal.','No source photo pixels/people/exhibit art embedded. No walking or photorealism claim.']}
(D/'pearl-gallery-petal-public.json').write_text(json.dumps(rep,indent=2))
print(rep['counts'],rep['analyticWidthAudit'],rep['geometryRayAudit']['oldConcreteAndOther1546Within1M'])
