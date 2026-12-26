"""Wanxiang Tower: source-confirmed geometry-only near foreground landmark.
Actual OSM main-tower/podium plan, architect ~80m, contractor 19 floors.
Single historical roof corner check against already calibrated held-out view.
No raw source texture, no appearance reconstruction claim, no Blender.
"""
from pathlib import Path
import json, numpy as np, math, xml.etree.ElementTree as ET
from scipy.optimize import minimize_scalar
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;J=D.parent
O=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84']
r=ET.parse(J/'map/journey-corridor.osm').getroot();nodes={x.get('id'):(float(x.get('lon')),float(x.get('lat')))for x in r.findall('node')}
def get(id):
 w=r.find(f"way[@id='{id}']");q=np.array([nodes[t.get('ref')]for t in w.findall('nd')])[:-1];return (q-[O['lon'],O['lat']])*[O['metersPerDegLon'],-O['metersPerDegLat']]
outline=get('165166856');podium=get('520990203');towerRaw=get('520990204')
# Main part is rectangular with two intermediate collinear nodes; use actual corner points.
# raw [intermediate, corner, intermediate, corner,corner,corner]
A=towerRaw[[5,4,3,1]]
C=A.mean(0);base=json.load(open(J/'elevated-city-1506/city-mesh-1510-public.json'))['groundDatumY']
ca=json.load(open(J/'shanghai-118f-night-pose-1640/archive-camera-light-targets-public.json'))['calibration'];camera=np.array(ca['cameraWorldXYZ']);R=np.array(ca['worldToCVRows']);F=1500*50/36
def project(X):
 q=(np.asarray(X)-camera)@R.T;return q[:,:2]/q[:,2,None]*F+[750,500]
def xyz(p,h): return [float(p[0]),float(base+h),float(p[1])]
# Read roof corners on 1500x1000 scaled archived image, frozen before fit.
# Use near/front and east/right roof corners for height fit; retain west
# front corner and far rear corner independently withheld. Height fit may
# absorb residual camera pose and map/model differences; architect nominal ~80m.
marks=np.array([[212.,685.],[301.,695.],[258.,735.],[179.,721.]])
def roof(H):return project([xyz(p,H)for p in A])
def err(H):return np.sum((roof(H)[[1,2]]-marks[[1,2]])**2)+((H-80)/3)**2
fit=minimize_scalar(err,bounds=(76,84),method='bounded').x
H=float(fit);Ypod=13.;cap=4.8;low=Ypod;high=H-cap;pitch=(high-low)/8
# Exact observed day form: white stone rectangular frame, dark recessed
# two-story glazing. Historical white architectural illumination is an
# approximate emission material suggestion, not current light choreography.
MATS=[
 dict(name='white limestone main stone',baseColorLinear=[.63,.62,.57],roughness=.75,metallic=0,nightEmissionColorLinear=[.72,.79,.93],nightEmissionStrength=.34),
 dict(name='cream white illuminated stone framing',baseColorLinear=[.73,.72,.67],roughness=.60,metallic=0,nightEmissionColorLinear=[.76,.84,1.0],nightEmissionStrength=.75),
 dict(name='dark green-gray recessed glazing unlit',baseColorLinear=[.065,.13,.14],roughness=.26,metallic=.35,nightEmissionColorLinear=[.09,.15,.18],nightEmissionStrength=.022),
 dict(name='occasionally occupied cool window',baseColorLinear=[.11,.17,.18],roughness=.28,metallic=.26,nightEmissionColorLinear=[.52,.80,.88],nightEmissionStrength=.29),
 dict(name='occasionally occupied warm window',baseColorLinear=[.18,.18,.12],roughness=.31,metallic=.2,nightEmissionColorLinear=[1.0,.60,.25],nightEmissionStrength=.44),
 dict(name='dark roof membrane and mechanical core',baseColorLinear=[.032,.034,.038],roughness=.86,metallic=0,nightEmissionColorLinear=[.035,.042,.065],nightEmissionStrength=.0),
 dict(name='white exterior architectural point fixture',baseColorLinear=[.9,.9,.85],roughness=.40,metallic=.2,nightEmissionColorLinear=[.82,.94,1.],nightEmissionStrength=7.),
 dict(name='dark mullion and sub-floor divider',baseColorLinear=[.06,.07,.07],roughness=.36,metallic=.65,nightEmissionColorLinear=[.08,.09,.10],nightEmissionStrength=.005),
 dict(name='warm podium light',baseColorLinear=[.85,.73,.50],roughness=.50,metallic=0,nightEmissionColorLinear=[1.,.64,.24],nightEmissionStrength=2.1),
]
V=[];FACES=[];MAT=[]
def add(v,f,m):
 k=len(V);V.extend(v)
 for face in f:
  for j in range(1,len(face)-1):FACES.append((k+face[0],k+face[j],k+face[j+1]));MAT.append(m)
def quad(v,m):add(v,[(0,1,2,3)],m)
def box(c,u,v,w,m):
 c,u,v,w=map(np.array,(c,u,v,w));p=[(c+i*u+j*v+k*w).tolist()for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(p,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def linebox(a,b,midH,h,depth,m):
 a,b=np.asarray(a),np.asarray(b);u=(b-a)/2;n=np.array([-u[1],u[0]])/np.linalg.norm(u)
 box(xyz((a+b)/2,midH),[u[0],0,u[1]],[0,h/2,0],[n[0]*depth/2,0,n[1]*depth/2],m)
def cyl(p,r,h0,h1,m,N=48,cap=True):
 u=np.arange(N)*2*np.pi/N;A0=[xyz(p+r*np.array([np.cos(t),np.sin(t)]),h0)for t in u];A1=[xyz(p+r*np.array([np.cos(t),np.sin(t)]),h1)for t in u];faces=[(i,(i+1)%N,(i+1)%N+N,i+N)for i in range(N)]
 if cap:faces += [tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]
 add(A0+A1,faces,m)
# Concave polygon roof via robust simple ear clipping.
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def triang(poly):
 a=np.asarray(poly);idx=list(range(len(a)));sign=1 if sum(cross(a[i],a[(i+1)%len(a)])for i in idx)>0 else -1;out=[]
 def inside(p,A,B,C):return all(sign*cross(y-x,p-x)>=-1e-8 for x,y in [(A,B),(B,C),(C,A)])
 while len(idx)>3:
  found=False
  for j,k in enumerate(idx):
   i,l=idx[j-1],idx[(j+1)%len(idx)]
   if sign*cross(a[k]-a[i],a[l]-a[k])<1e-7:continue
   if any(inside(a[t],a[i],a[k],a[l])for t in idx if t not in [i,k,l]):continue
   out.append((i,k,l));idx.pop(j);found=True;break
  if not found:raise RuntimeError('polygon triangulation failed')
 out.append(tuple(idx));return out
# Actual 3-story podium mapped footprint, estimated floor heights.
add([xyz(p,Ypod)for p in podium],triang(podium),5)
for aa,bb in zip(podium,np.roll(podium,-1,axis=0)):
 e=bb-aa;L=np.linalg.norm(e);n=np.array([-e[1],e[0]])/L
 if np.dot(n,(aa+bb)/2-C)<0:n=-n
 quad([xyz(aa,0),xyz(bb,0),xyz(bb,Ypod),xyz(aa,Ypod)],2)
 bays=max(2,round(L/3.5))
 for k in range(bays+1):
  q=aa+e*k/bays+n*.04
  box(xyz(q,Ypod/2),[e[0]/L*.25,0,e[1]/L*.25],[0,Ypod/2,0],[n[0]*.26,0,n[1]*.26],1)
  if k%2==0:box(xyz(q+n*.3,1.0),[.13,0,0],[0,.1,0],[0,0,.13],8)
 for h in [Ypod-0.3,4.3,8.6]:linebox(aa+n*.055,bb+n*.055,h,.34,.32,0)
# Rectangular tower. 10 vertical bays per visible face, 8 two-floor rows
# from seen historic image and 16 official tower storeys. Unseen faces same
# architecture, window occupancy inferred deterministically.
rng=np.random.default_rng(1644);bays=10
winCounts=[0,0,0]
for face,(aa,bb) in enumerate(zip(A,np.roll(A,-1,axis=0))):
 e=bb-aa;L=np.linalg.norm(e);n=np.array([-e[1],e[0]])/L
 if np.dot(n,(aa+bb)/2-C)<0:n=-n
 # Continuous stone backing column wall. Glass openings inset behind grid.
 q0=aa-n*.20;q1=bb-n*.20
 quad([xyz(q0,0),xyz(q1,0),xyz(q1,high),xyz(q0,high)],2)
 # Wall cap/parapet from roof top to first two-storey window opening.
 quad([xyz(aa,high),xyz(bb,high),xyz(bb,H),xyz(aa,H)],0)
 # Ledge trim, vertical frames, and uniform horizontal framing.
 for k in range(bays+1):
  q=aa+e*k/bays+n*.025
  box(xyz(q,(low+high)/2),[e[0]/L*.26,0,e[1]/L*.26],[0,(high-low)/2,0],[n[0]*.14,0,n[1]*.14],1)
 for row in range(9):linebox(aa+n*.03,bb+n*.03,low+row*pitch,.58,.29,1)
 # Recessed independent windows; subtle inner divider shows two storeys.
 for row in range(8):
  for k in range(bays):
   p0=aa+e*(k+.12)/bays-n*.115;p1=aa+e*(k+.88)/bays-n*.115
   a0=low+row*pitch+.35;a1=low+(row+1)*pitch-.35
   choice=int(rng.choice([2,3,4],p=[.78,.18,.04]));winCounts[choice-2]+=1
   quad([xyz(p0,a0),xyz(p1,a0),xyz(p1,a1),xyz(p0,a1)],choice)
   linebox(p0+n*.04,p1+n*.04,(a0+a1)/2,.12,.08,7)
   # Visible historic upward illumination small point light at each sill,
   # approximated white emissive fixture, not modeled lighting program.
   mid=(p0+p1)/2+n*.32
   box(xyz(mid,low+row*pitch+.03),[.115,0,0],[0,.075,0],[0,0,.115],6)
 # Discrete roof edge fixtures seen all along the visible upper edge.
 for k in range(bays):
  q=aa+e*(k+.5)/bays-n*.08
  box(xyz(q,H+.02),[.09,0,0],[0,.06,0],[0,0,.09],6)
# Actual dark flat roof with parapet and circular mechanical core visible
# from above. Approx. central radius 9m and 1.6m ring height, not survey.
add([xyz(x,H-.32)for x in A],[(0,1,2,3)],5)
for aa,bb in zip(A,np.roll(A,-1,axis=0)):linebox(aa,bb,H-.22,.55,.38,5)
cyl(C,8.9,H-.30,H+.95,5,64,True)
# Photo shows four round vents near a rear edge; approximate placement.
edge=A[1]-A[0];dir=edge/np.linalg.norm(edge);back=(A[0]+A[1])/2;inward=(C-back)/np.linalg.norm(C-back)
for k in range(4):cyl(back+inward*4.5+dir*((k-1.5)*3.0),1.1,H-.28,H+.42,5,28,True)
v=np.array(V,np.float32);f=np.array(FACES,np.int32);m=np.array(MAT,np.int16);n=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
# Discard no faces except fan-capped disk triangles with repeated collinear
# points should not be present. Verify no nonfinite values.
assert np.isfinite(v).all() and (n>1e-7).all()
np.savez_compressed(D/'wanxiang-mesh.npz',vertices=v,triangles=f,material_ids=m)
rr=[]
for i in range(4):
 rr.append(dict(corner=i,role='fit-height'if i in [1,2]else'withheld',worldXZ=A[i].tolist(),observedXY=marks[i].tolist(),predNominal80XY=roof(80)[i].tolist(),predFittedXY=roof(H)[i].tolist(),nominal80errorPx=float(np.linalg.norm(roof(80)[i]-marks[i])),fitErrorPx=float(np.linalg.norm(roof(H)[i]-marks[i]))))
src=J/'shanghai-118f-fixture-materials-candidate/reference-private/deck-interior-alt.jpg';im=Image.open(src).resize((1500,1000));d=ImageDraw.Draw(im)
d.line([tuple(q)for q in roof(80)]+[tuple(roof(80)[0])],fill='#68b5ff',width=2);d.line([tuple(q)for q in roof(H)]+[tuple(roof(H)[0])],fill='#50ffb0',width=2)
for i,(x,y)in enumerate(marks):d.ellipse((x-3,y-3,x+3,y+3),outline='#ffca45',width=2)
im.crop((140,655,345,930)).resize((615,825)).save(D/'roof-fit-private.jpg',quality=94)
report=dict(status='source-identified Wanxiang Plaza physical landmark candidate; no actual render',
 identity={'name':'Wanxiang Plaza Office Building / Wanxiang Tower / 万向大厦','wholeMapWay':'165166856','podiumMapWay':'520990203','towerMapWay':'520990204','OSMAttribution':'OpenStreetMap contributors ODbL1.0','architectSource':'https://www.gmp.de/en/projects/524/wanxiang-plaza-office-building','architectFacts':'Approximately 80m, square plan enclosing circular core, white natural stone, two-storey windows, 2007–2010','contractorSource':'https://qingtai-group.com/index.php?c=show&id=49','contractorFacts':'19 above-ground floors, floors 1–3 podium, tower floors 4–19. OSM part levels=35 conflicts; use primary source.'},
 centerXZ=C.tolist(),mappedTowerCornersXZ=A.tolist(),mappedPodiumXZ=podium.tolist(),mappedWholeXZ=outline.tolist(),towerSideLengthsM=np.linalg.norm(np.roll(A,-1,axis=0)-A,axis=1).tolist(),baseY=base,nominalArchitectHeightM=80.,effectivePhotoConstrainedHeightM=H,roofHeightFitNote='2 selected roof corners with fixed archived camera and actual OSM footprint; bounded 76–84m around published approximate 80m. Candidate fit may absorb camera/model uncertainty, NOT measured architectural height.',podiumHeightAssumedM=Ypod,upperCapHeightAssumedM=cap,windowBaysPerSide=10,twoStoreyWindowRows=8,windowColorCounts=winCounts,roofCoreRadiusMEstimated=8.9,towerRoofFit=rr,
 withheldNominalMedianPx=float(np.median([rr[i]['nominal80errorPx']for i in [0,3]])),withheldFitMedianPx=float(np.median([rr[i]['fitErrorPx']for i in [0,3]])),mesh=dict(vertices=len(v),triangles=len(f),nondegenerate=int((n>1e-7).sum()),materialTriangles={str(k):int((m==k).sum())for k in set(m.tolist())}),materials=MATS,
 imageSource={'page':'https://commons.wikimedia.org/wiki/File:View_from_the_Shanghai_Tower_observatory_deck.jpg','author':'Chatterjee.kaushik','license':'CC BY-SA 4.0','date':'2019-09-24','sourceUse':'Only manual roof corner/observed architectural grid and aggregate illumination interpretation. No source pixels embedded.'},
 renderIntegration='Replace only generic Wanxiang whole building/parts 165166856, 520990203, 520990204; preserve unrelated adjacent geometry. Coordinates x east y up z south. Use material IDs and night emission suggestions; actual luminance not yet calibrated by render.',
 limits=['Historically observed 2019 facade lighting and 19-storey architect/contractor facts, not exact current individual luminaire conditions. White grid emission surrogate and window occupancy are inferred.','Mapped plan and source-constrained roof height, no complete multi-view building measurement. Exact podium height, bay count other faces, cap, roof core details inferred.','Opaque glazing approximation; no building interiors or walking access. No source image textures, no actual Blender render.'])
json.dump(report,open(D/'wanxiang-public.json','w'),indent=2);print(json.dumps({'center':report['centerXZ'],'sides':report['towerSideLengthsM'],'effectiveH':H,'roofFit':rr,'mesh':report['mesh'],'medianHoldout':report['withheldFitMedianPx']},indent=2))
