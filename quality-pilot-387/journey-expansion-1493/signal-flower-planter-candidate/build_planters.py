"""Separate physical flower barrier candidate, directly source-constrained row only.
No opaque broad vegetation, no path alteration, no unobserved module extension.
"""
import json,math,numpy as np
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
V=[];F=[];M=[];UV=[];materials=[];rng=np.random.default_rng(1627);up=np.array([0.,1.,0.])
def material(name,rgb,rough=.8,**k):
 materials.append(dict(name=name,rgb=rgb,roughness=rough,**k));return len(materials)-1
pal=json.load(open(O/'planter-source-palette-public.json'))
white=material('cool ivory molded white planter, authored physical estimate',(.73,.75,.77),.84,sourceObservedMedianSRGB=pal['whiteSRGB10_50_90'][1])
whiteShadow=material('molded recess shaded ivory',(.55,.57,.59),.84)
whiteLip=material('matte white rim',(.79,.81,.82),.83)
black=material('dark source-visible foot/plinth inferred',(.025,.028,.03),.84)
soil=material('dark planting mix',(.045,.035,.023),.96)
green=[material('bedding leaf '+str(i),v,.76) for i,v in enumerate([(.032,.075,.024),(.045,.105,.033),(.06,.14,.04),(.025,.052,.02),(.055,.09,.029)])]
flower=[material('crimson flower petals '+str(i),v,.67,sourceObservedMedianSRGB=pal['redSRGB10_50_90'][1]) for i,v in enumerate([(.26,.018,.042),(.42,.023,.052),(.32,.012,.030),(.50,.041,.084),(.18,.009,.027),(.38,.020,.055),(.30,.025,.067)])]
flowerCore=material('red flower core dark burgundy',(.12,.012,.032),.81)
def unit(x):return x/max(np.linalg.norm(x),1e-12)
def tri(a,b,c,m):
 a,b,c=np.array(a),np.array(b),np.array(c)
 if np.linalg.norm(np.cross(b-a,c-a))<1e-9:return
 j=len(V);V.extend([a,b,c]);F.append([j,j+1,j+2]);M.append(m);UV.append([[0.,0.],[1.,0.],[1.,1.]])
def quad(a,b,c,d,m,normal=None):
 if normal is not None and np.dot(np.cross(b-a,c-a),normal)<0:b,d=d,b
 tri(a,b,c,m);tri(a,c,d,m)
def prism(poly,y0,y1,m,cap=None):
 poly=np.asarray(poly);c=poly.mean(0);p=np.c_[poly[:,0],np.full(len(poly),y0),poly[:,1]];q=np.c_[poly[:,0],np.full(len(poly),y1),poly[:,1]]
 for i in range(len(poly)):
  j=(i+1)%len(poly);n=np.r_[0.,0.,0.];n[[0,2]]=unit((poly[i]+poly[j])/2-c);quad(p[i],p[j],q[j],q[i],m,n)
 for i in range(1,len(poly)-1):
  a,b,d=q[0],q[i],q[i+1]
  if np.cross(b-a,d-a)[1]<0:b,d=d,b
  tri(a,b,d,cap if cap is not None else m);tri(a-up*(y1-y0),d-up*(y1-y0),b-up*(y1-y0),m)
def rect(c,u,n,L,W):
 return np.array([c+u*a+n*b for a,b in [(-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2)]])
def point(xz,y):return np.array([xz[0],y,xz[1]])
def box_mold(c,u,n,L,W,y0,h):
 """Tapered body with repeated sculptural wave recesses physically cut into wall mesh.
 As-built relief topology/section estimated from the visible three/four stacked motifs."""
 pp=rect(c,u,n,L,W);base=rect(c,u,n,L*.83,W*.83)
 for k in range(4):
  k1=(k+1)%4;a,b=base[k],base[k1];aa,bb=pp[k],pp[k1];normal=unit((aa+bb)/2-c)
  us=np.linspace(0.,1.,32 if k%2==0 else 22);vs=np.linspace(0.,1.,32);grid=np.zeros((len(vs),len(us),3));disp=np.zeros((len(vs),len(us)))
  for j,v in enumerate(vs):
   for i,s in enumerate(us):
    xz=(1-v)*(a+s*(b-a))+v*(aa+s*(bb-aa))
    # Open wave/chevron scallops observed on vessel sides. Round recessed bands end before corners.
    margin=np.clip(min(s,1-s)*10.,0,1);phase=v-(.13+.15*np.abs(2*s-1))
    grooves=sum(np.exp(-((phase-g)/.047)**2)for g in [.12,.36,.60,.84])
    amp=-.035*min(1.,grooves)*margin*np.clip(min(v,1-v)*10.,0,1)
    disp[j,i]=amp;grid[j,i]=point(xz+normal*amp,y0+v*h)
  for j in range(len(vs)-1):
   for i in range(len(us)-1):
    m=whiteShadow if np.mean(disp[j:j+2,i:i+2])<-.021 else white
    N=np.array([normal[0],0,normal[1]])
    quad(grid[j,i],grid[j,i+1],grid[j+1,i+1],grid[j+1,i],m,N)
 # Raised rim and inset dirt, dark pedestal below.
 prism(rect(c,u,n,L+.018,W+.018),y0+h-.045,y0+h+.035,whiteLip)
 prism(rect(c,u,n,L-.09,W-.075),y0+h+.037,y0+h+.046,soil)
 prism(rect(c,u,n,L*.72,W*.72),y0-.10,y0,black)
 # Visible recessed black support channels/feet inferred, not wheel mechanisms.
 for a in [-.34,.34]:prism(rect(c+u*(a*L),u,n,L*.17,W*.68),y0-.135,y0-.075,black)
def stem(a,b,rad,m):
 t=unit(b-a);h=unit(np.cross(t,[0,0,1]))if abs(t[2])<.9 else unit(np.cross(t,[1,0,0]));v=np.cross(t,h);N=6
 for i in range(N):
  j=(i+1)%N;a0=2*np.pi*i/N;a1=2*np.pi*j/N;r0=(np.cos(a0)*h+np.sin(a0)*v);r1=(np.cos(a1)*h+np.sin(a1)*v)
  quad(a+r0*rad,a+r1*rad,b+r1*rad*.80,b+r0*rad*.80,m)
def leaf(a,angle,length,width,rise,m):
 d=np.array([np.cos(angle),0,np.sin(angle)]);n=np.array([-d[2],0,d[0]])
 mid=a+d*length*.52+up*rise;tip=a+d*length+up*(rise*.4);left=mid+n*width*.5;right=mid-n*width*.5;fold=mid+up*.014
 tri(a,left,fold,m);tri(left,tip,fold,m);tri(tip,right,fold,m);tri(right,a,fold,m)
def blossom(c,size,normal):
 # Individual overlapping thin petal shapes, radially curved into a composite flower head.
 normal=unit(normal);h=unit(np.cross(normal,[0,0,1]))if abs(normal[2])<.92 else unit(np.cross(normal,[1,0,0]));v=np.cross(normal,h)
 # Two rings; retain varied red hues and dark center. Species deliberately not asserted.
 for ring,count,rad in [(0,10,size),(1,6,size*.62)]:
  theta0=rng.uniform(0,np.pi)
  for j in range(count):
   t=theta0+2*np.pi*j/count+rng.uniform(-.12,.12);d=np.cos(t)*h+np.sin(t)*v;n=-np.sin(t)*h+np.cos(t)*v
   r0=size*(.10 if ring==0 else .04);a=c+d*r0+normal*(.003+ring*.004)
   mid=c+d*(rad*.60)+normal*(size*(.16+ring*.08));tip=c+d*rad+normal*(size*.08)
   w=size*(.22 if ring==0 else .17);m=int(rng.choice(flower,p=[.17,.15,.18,.09,.15,.16,.10]))
   l=mid+n*w;r=mid-n*w;fold=mid+normal*size*.06
   tri(a,l,fold,m);tri(l,tip,fold,m);tri(tip,r,fold,m);tri(r,a,fold,m)
 for j in range(8):
  a=2*np.pi*j/8;b=2*np.pi*(j+1)/8;x=c+normal*size*.11
  tri(x,x+size*.17*(np.cos(a)*h+np.sin(a)*v),x+size*.17*(np.cos(b)*h+np.sin(b)*v),flowerCore)
r=json.load(open(O/'planter-row-fit-private.json'));p=np.array(r['flowerCenterXYZ']);ex=json.load(open(O/'planter-extra-centers-private.json'))['rows'];points=np.vstack([p]+[np.array(ex[str(i)]['xyz'])[None,:]for i in [5,6,7]])
b=np.array(json.load(open(O/'planter-bottom-fit-private.json'))['whiteShellBottomCandidateXYZ']);exb=np.array(json.load(open(O/'extra-base-fit-private.json'))['whiteShellBottomCandidateXYZ']);base=np.vstack([b,exb]);L,W,h,along,lat=json.load(open(O/'terminal-box-fit-private.json'))['parametersLengthWidthHeightAlongLat']
u=unit((p[1]-p[0])[[0,2]]);n=np.array([-u[1],u[0]]);centers=points[:,[0,2]]+u*along+n*lat
# Measured repeat centers, no extrapolated placement. Pot length bounded by observed intercenter spacing to avoid intersection.
rows=[];polys=[];flowerCount=0;leafCount=0
for i,c in enumerate(centers):
 dist=[float(np.linalg.norm(centers[j]-c))for j in [i-1,i+1]if 0<=j<len(centers)]
 LL=min(L,min(dist)-.055)if dist else L
 y0=float(base[i,1]);rim=y0+h+.045
 box_mold(c,u,n,LL,W,y0,h)
 # Source flower center and shell rim determine mound height; cap upper bound keeps individual form realistic.
 cap=float(np.clip(points[i,1]+.08,rim+.22,rim+.48));clamp=cap!=float(points[i,1]+.08)
 # Flower surface offsets are physical approximation within observed pot box footprint.
 # Use dense jittered ellipsoidal bedding, not opaque connected hedge.
 mound_c=centers[i]+n*.08
 rx=LL*.49;rz=W*.54
 samples=[]
 nx=17;nz=10
 for a in range(nx):
  for b0 in range(nz):
   xx=((a+rng.uniform(.1,.9))/nx*2-1)*rx;zz=((b0+rng.uniform(.1,.9))/nz*2-1)*rz;rho=(xx/rx)**2+(zz/rz)**2
   if rho>1.10:continue
   top=rim+.045+(cap-rim-.045)*np.sqrt(max(.0,1-min(rho,.99)));yy=top+rng.uniform(-.018,.016);xz=mound_c+u*xx+n*zz
   # slight petal tilt varies around mound while actual blossom size is visually bounded.
   nn=unit(np.array([0,.95,0])+np.array([u[0]*xx/rx+n[0]*zz/rz,0,u[1]*xx/rx+n[1]*zz/rz])*.32+rng.normal(0,.075,3))
   c3=point(xz,yy);size=rng.uniform(.032,.052)
   blossom(c3,size,nn);flowerCount+=1;samples.append(c3)
   if rng.random()<.40:
    a3=c3-up*.11;stem(a3,c3,.0025,int(rng.choice(green)))
 # Additional small perimeter petal clusters, fill source observed red scalloped edge.
 for k in range(36):
  t=2*np.pi*(k+rng.uniform(-.23,.23))/36;xx=rx*.95*np.cos(t);zz=rz*.95*np.sin(t);xz=mound_c+u*xx+n*zz;yy=rim+rng.uniform(.08,.18);c3=point(xz,yy);nn=unit(up*.60+np.array([u[0]*np.cos(t)+n[0]*np.sin(t),0,u[1]*np.cos(t)+n[1]*np.sin(t)])*.6)
  blossom(c3,rng.uniform(.026,.047),nn);flowerCount+=1
 for k in range(112):
  angle=rng.uniform(0,2*np.pi);rad=np.sqrt(rng.random());xx=rx*rad*np.cos(angle);zz=rz*rad*np.sin(angle);xz=mound_c+u*xx+n*zz;yy=rim+rng.uniform(.02,.10)+(cap-rim)*.24*(1-rad)
  leaf(point(xz,yy),rng.uniform(0,2*np.pi),rng.uniform(.06,.14),rng.uniform(.028,.065),rng.uniform(.015,.06),int(rng.choice(green)));leafCount+=1
 poly=rect(c,u,n,LL+.02,W+.02);polys.append(poly);rows.append({'i':i,'flowerCenterXYZObservedFit':points[i].tolist(),'shellCenterXZ':c.tolist(),'shellBottomYFit':y0,'groundFootYInferred':y0-.135,'rimY':rim,'moundCrownYInferred':cap,'capClampedToBound':bool(clamp),'boxLengthM':LL,'boxWidthM':W})
# Clearance to preserved map candidate corridor and the source-constrained stair opening footprint.
route=np.array(json.load(open(P/'journey-contract-1496-public.json'))['routeGeometry'][0]['polylineXZ']);a,b=route[:-1],route[1:];d=b-a
def mindist(points):
 vals=[]
 for x in points:
  t=np.clip(((x-a)*d).sum(1)/(d*d).sum(1),0,1);vals.append(np.linalg.norm(x-(a+t[:,None]*d),axis=1).min())
 return float(min(vals))
minroute=min(mindist(p)for p in polys)
# SAT separation to ensure the row does not close source-observed inter-module gaps; no unobserved pots.
def sep(a,b):
 gaps=[]
 for axis in [u,n]:
  aa=a@axis;bb=b@axis;gaps.append(max(aa.min()-bb.max(),bb.min()-aa.max()))
 return float(max(gaps))
gaps=[sep(polys[i],polys[i+1])for i in range(len(polys)-1)];assert min(gaps)>0
V=np.array(V,'f4');F=np.array(F,'i4');M=np.array(M,'i2');UV=np.array(UV,'f4');area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2
assert np.isfinite(V).all()and (area>1e-9).all()and len(F)==len(M)==len(UV)
np.savez_compressed(O/'signal-flower-row-geometry-v1-private.npz',V=V,F=F,M=M,UV=UV)
report={'format':'V=(X,Y,Z) local, Blender=(X,-Z,Y); F triangles, M material indices, UV corners. All physical materials, no third-party texture atlas.','materials':materials,'triangleCount':len(F),'minTriangleAreaM2':float(area.min()),'selectedObservedModules':len(rows),'bodyDimensionSilhouetteFit':json.load(open(O/'terminal-box-fit-private.json')),'rowSpanCenterToCenterM':float(np.linalg.norm(centers[-1]-centers[0])),'adjacentVesselFootprintSeparationM':gaps,'individualFlowerHeads':flowerCount,'individualGreenLeaves':leafCount,'moduleRows':rows,'minMappedCandidateWalkCenterlineClearanceFromVesselM':minroute,'wholePhotoValidation':json.load(open(O/'whole-planter-validation-public.json')),'sourceObservedPalette':pal,'limits':'Eight source-visible red mound centers; initial five fit shared pitch, next three independently localized; no extrapolation to obscured modules or through visible end gap. Terminal white body silhouette dimensions fit; tapered shell relief, black foot depth and bloom geometry authored approximations. No surveyed ground elevations under pots, feet inferred; verify terrain contact. Source dusk RGB not optical albedo; neutral physical materials approximate. Mapped main route distance is geometrical only, not collision or lower access certification.'}
(O/'signal-flower-row-geometry-v1-public.json').write_text(json.dumps(report,indent=2));print('row',len(rows),'tris',len(F),'flowers',flowerCount,'leaves',leafCount,'length',report['rowSpanCenterToCenterM'],'gaps',gaps,'clearance',minroute)
