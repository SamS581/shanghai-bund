"""Observed west-shore lamp silhouette, same physical lamp in source63/65/66.
Reserve64 not fit; original 62 and 70 contain different/not-visible fixtures.
Local project frame XYZ: X east, Y up, Z south; no source pixels embedded.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;J=D.parent
a=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=a['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def project(x,i):
 d=x-C[i];return np.array([449.5+600*d@r/(d@f),299.5-600*d@u/(d@f)])
# cap center, bottom of luminous shade, shaft foot on top of visible stone pier.
obs={63:[[668.5,341],[668.5,373],[671,491]],65:[[406,343],[405.5,372],[405,483.5]],66:[[262.5,348],[263,377],[263,491]],64:[[532,341],[532,369],[532,477]]}
train=[63,65,66];reserve=[64]
def points(z):return np.array([[z[0],y,z[1]]for y in z[2:]])
def fun(z):return np.concatenate([project(p,i)-o for i in train for p,o in zip(points(z),obs[i])])
fit=least_squares(fun,[219.6,531.7,1.3,.5,-2.3],loss='linear')
X,Z,yt,yn,yb=fit.x;P=points(fit.x)
errors={str(i):[float(np.linalg.norm(project(p,i)-o))for p,o in zip(P,obs[i])]for i in obs}
# Width observations from emissive shade, lower rim, and shaft in same frames.
# Pixel edges uncertain ±1.5px, rim widths approximate due glare.
sil={63:[20.,11.,3.1],65:[18.5,10.,3.0],66:[19.0,10.,3.0]}
W=[]
for i,px in sil.items():
 # Perspective scale at representative silhouette height.
 dist=np.dot(np.array([X,(yt+yn)/2,Z])-C[i],f);W.append(np.array(px)*dist/600.)
diam,rim,shaft=np.median(W,axis=0);rad=diam/2;r0=rim/2;rs=shaft/2
# Luminous bowl silhouette: widest near cap, narrows to flat bottom,
# rounded convex walls and shallow gray dome. Exact out-of-view back geometry
# estimated axisymmetric. Source support top cap on stone pier, bottom obscured.
MAT=[
 {'name':'dark charcoal painted metal shaft','rgb':[.112,.118,.11],'roughness':.52,'metallic':.47},
 {'name':'dark aged base sleeve','rgb':[.065,.071,.063],'roughness':.6,'metallic':.38},
 {'name':'gray olive shallow reflector cap','rgb':[.31,.307,.26],'roughness':.49,'metallic':.33},
 {'name':'warm pale yellow translucent glowing shade','rgb':[.98,.87,.34],'roughness':.48,'metallic':0.,'emissionRgb':[1.,.85,.28],'emissionStrengthDusk':2.1,'emissionStrengthDay':0.0},
 {'name':'lower dark metal shade collar','rgb':[.095,.101,.084],'roughness':.44,'metallic':.53},
 {'name':'inferred local gray stone pier','rgb':[.40,.405,.38],'roughness':.85,'metallic':0.},
 {'name':'inferred stone coping','rgb':[.50,.49,.45],'roughness':.83,'metallic':0.}
]
V=[];F=[];M=[];UV=[];parts=[]
def add(v,polys,mat,label):
 v=np.asarray(v,float);tri=[]
 for p in polys:
  for j in range(1,len(p)-1):tri.append((p[0],p[j],p[j+1]))
 t=np.asarray(tri,int);e=np.sort(np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]],axis=1);assert np.all(np.unique(e,axis=0,return_counts=True)[1]==2),label
 q=v-v.mean(0);vol=np.einsum('ij,ij->i',q[t[:,0]],np.cross(q[t[:,1]],q[t[:,2]])).sum()/6
 assert abs(vol)>1e-10 and np.isfinite(vol)
 if vol<0:t=t[:,::-1];vol=-vol
 uv0=np.zeros((len(t),3,2),np.float32)
 # Procedural repeating UV, no external color copied.
 for k,ids in enumerate(t):
  pts=v[ids];xy=pts[:,[0,2]]-[X,Z];ang=(np.arctan2(xy[:,1],xy[:,0])/(2*np.pi))%1
  if np.ptp(ang)>.5:ang[ang<.5]+=1
  uv0[k]=np.column_stack([ang,(pts[:,1]-yb)/(yt-yb)])
 off=len(V);V.extend(v.tolist());F.extend((t+off).tolist());M.extend([mat]*len(t));UV.extend(uv0.tolist());parts.append({'name':label,'triangles':len(t),'volumeM3':float(vol),'material':mat})
def lathe(profile,mat,label,N=40):
 # (world Y,radius), strict increasing vertical station except narrow brim.
 Y=np.array(profile,float);ang=np.arange(N)*2*np.pi/N;v=np.array([[X+rad0*np.cos(a),yy,Z+rad0*np.sin(a)] for yy,rad0 in profile for a in ang])
 faces=[tuple(range(N-1,-1,-1))]
 for i in range(len(profile)-1):
  for j in range(N):
   k=i*N;j1=(j+1)%N;faces.append((k+j,k+j1,k+N+j1,k+N+j))
 faces.append(tuple((len(profile)-1)*N+np.arange(N)))
 add(v,faces,mat,label)
ht=yt-yn
# Foot is top of existing pier according to source, not ground plane.
# Dark lower collar 0.78m inferred from visible sleeve extent relative to shaft.
lathe([(yb,rs*1.62),(yb+.035,rs*1.62),(yb+.085,rs*1.30),(yb+.77,rs*1.15)],1,'visible lower base sleeve, nominal flange')
lathe([(yb+.005,rs*1.06),(yb+.77,rs*1.05),(yn-.25,rs*.86),(yn-.14,rs*.88)],0,'observed slender tapered pole')
lathe([(yn-.22,rs*.90),(yn-.14,rs*1.02),(yn-.075,r0*.78),(yn-.012,r0*1.04),(yn+.018,r0*1.06)],4,'dark tapered connector below luminous shade')
lathe([(yn+.01,r0*.92),(yn+.045,r0),(yn+ht*.27,rad*.76),(yn+ht*.48,rad*.91),(yn+ht*.69,rad*.995),(yn+ht*.77,rad*.98)],3,'observed tapered luminous bowl')
lathe([(yn+ht*.75,rad*.98),(yn+ht*.79,rad*1.045),(yn+ht*.83,rad*1.04),(yn+ht*.91,rad*.82),(yt-.018,rad*.31),(yt,rad*.065)],2,'shallow domed cap and narrow rim')
def export(path):
 v=np.array(V,np.float32);t=np.array(F,np.int32);m=np.array(M,np.int16);uv=np.asarray(UV,np.float32)
 area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)
 assert (area>1e-8).all()
 np.savez_compressed(path,V=v,F=t,M=m,UV=uv)
 return dict(vertices=len(v),triangles=len(t),closedComponents=len(parts),minTriangleDoubleAreaM2=float(area.min()),parts=parts.copy(),boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()])
mesh=export(D/'east-visible-lamp-axis-unselected.npz')
# Optional source-shape pier: gray square coping visible under shaft, lower
# part occluded by bin/people. Do not infer actual local deck grade. Separate mesh.
V.clear();F.clear();M.clear();UV.clear();parts.clear()
def prism(xz,y0,y1,hx,hz,mat,label):
 # Square-rectangle profile nominal, source not enough to resolve real rotation.
 v=[[X+dx,y,Z+dz]for y in (y0,y1)for dx,dz in ((-hx,-hz),(hx,-hz),(hx,hz),(-hx,hz))]
 add(v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat,label)
prism([X,Z],yb-.82,yb-.09,.30,.28,5,'unseen stone pier body hypothesis')
prism([X,Z],yb-.09,yb,.355,.335,6,'visible lighter stone cap nominal')
pier=export(D/'optional-stone-pier-under-lamp-unselected.npz')
# Distinct lamp left of 63 and 64: report failed matching on untouched source62.
second={63:[[184,337],[184,373],[179,500]],64:[[77,335],[77,368],[70,486]],62:[[458,333],[458,378],[457,564]]}
def f2(z):return np.concatenate([project(p,i)-o for i in [63,64]for p,o in zip(points(z),second[i])])
z2=least_squares(f2,[213.5,522.8,1.3,.5,-2.3]).x;secondErr=[float(np.linalg.norm(project(p,62)-o))for p,o in zip(points(z2),second[62])]
old=json.load(open(J/'near-ferry-measured-rail-lamps-1584/rail-lamp-anchors-public.json'))['anchors'];oldaxes={x:old[x]['worldXYZ']for x in('lamp1_shade_top','lamp2_shade_top')}
oldProj={key:{str(i):project(np.array(p),i).tolist()for i in (62,65,70)}for key,p in oldaxes.items()}
report=dict(status='unselected observed lamp physical axis approximation; reserve alignment limited by existing near-field camera error',
 coordinateConvention='Project world XYZ: X east, Y up, Z south', perspective={'W':900,'H':600,'focalPx':600.,'forward':f.tolist(),'right':r.tolist(),'up':u.tolist()},
 sourceIds={'training':train,'sameFeatureReserve':reserve,'excludedDifferentOrOffFrame':[62,67,68,69,70]},
 sourceOrientation='prepare_signal_river_references_1689.py using corrected camera C/R from 1559 and river-landmarks target delta1666; no photo copied into mesh',
 trainingObservationsPixels={str(i):obs[i]for i in train},reserveObservationsPixels={str(i):obs[i]for i in reserve},
 pointsWorldXYZ={'capTop':P[0].tolist(),'shadeLowerRim':P[1].tolist(),'shaftFootOnPier':P[2].tolist()},
 reprojectionPixelErrorBySource=errors,trainingMedianErrorPx=float(np.median([e for i in train for e in errors[str(i)]])),reserveMedianErrorPx=float(np.median(errors['64'])),trainingBaselineMaxM=float(max(np.linalg.norm(C[i]-C[j])for i in train for j in train)),
 silhouetteWidthMeasurementsPx={str(i):v for i,v in sil.items()},physicalSilhouetteDimensionsM={'totalCapToFootHeight':yt-yb,'headHeight':ht,'maxVisibleShadeDiameter':float(diam),'lowerRimDiameter':float(rim),'shaftDiameter':float(shaft)},
 previous1588axes=oldaxes,previousAxesProjectionPixels=oldProj,previousAxesPlanDistanceM={k:float(np.linalg.norm(P[0,[0,2]]-np.array(v)[[0,2]]))for k,v in oldaxes.items()},
 noDuplicateEvidence='Existing source65 CP833 actual east-facing screenshot has no lamp at this silhouette. Prior 1588 mapped axes far outside east image. Visibility of other legacy lamps elsewhere not assessed.',
 materials=MAT,lampMesh=mesh,optionalPierMesh=pier,
 rejectedSecondLamp={'training':[63,64],'reserve':[62],'reservePixelErrors':secondErr,'reason':'Short baseline and existing calibration drift; do not promote second reconstructed lamp.'},
 caveats=['Source64 reserve residual is substantial; no precise survey claim. Use candidate only for real rendered comparisons, not a definitive geometric placement.','Pole appears round with base sleeve, head tapered glass and shallow cap. Exact unseen rear, hardware profile and absolute color/emission uncertain. Shaft foot triangulated on visible local stone cap. Optional pier height/footprint inferred and should be omitted if existing local support matches.','No physical ground or rail changed, no texture copying, no actual renderer test.'])
(D/'east-visible-lamp-public.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('trainingObservationsPixels','reserveObservationsPixels','materials','lampMesh','optionalPierMesh','previousAxesProjectionPixels')},indent=2))
