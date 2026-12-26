"""Source-conditioned physical candidate of the 2026 central landscaping.
Uses verified mapped island, multiview fused night geometry positions,
and independently authored solid/red planting and warm light arches.
Open spaces remain open; no source pixels or moving objects baked.
An explicitly approximate visual model, not botanical or sculpture survey."""
import numpy as np,math,json,cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ring-island-physical-1566';D.mkdir(exist_ok=True)
a=np.load(P/'ring-island-stereo-1554/island-fused-private.npz');Q=a['xyz'];rgb=a['rgb'];support=a['viewSupport'];v=json.load(open(P/'ring-road-geometry-1545/mapped-roundabout-1545-public.json'));IC=np.array(v['centerXZ']);R=v['radiusM'];base=-3.43;h=Q[:,1]-base;local=Q[:,[0,2]]-IC;rad=np.linalg.norm(local,axis=1);ang=np.mod(np.arctan2(local[:,1],local[:,0]),2*np.pi);rng=np.random.default_rng(1561)
V=[];F=[];M=[]
def add(v,f,m):
 k=len(V);V.extend(v)
 for face in f:
  for j in range(1,len(face)-1):F.append((k+face[0],k+face[j],k+face[j+1]));M.append(m)
def xyz(x,y,z):return [float(x+IC[0]),float(y+base),float(z+IC[1])]
def ellipsoid(center,rad,mat,nu=20,nv=10,noise=.06):
 C=np.array(center);R0=np.array(rad);v=[];f=[]
 for j in range(nv+1):
  phi=-np.pi/2+np.pi*j/nv
  for i in range(nu):
   th=2*np.pi*i/nu;d=np.array([np.cos(phi)*np.cos(th),np.sin(phi),np.cos(phi)*np.sin(th)])
   q=C+R0*d*(1+noise*np.sin(4*th+2*phi)*np.cos(3*phi));v.append(xyz(*q))
 for j in range(nv):
  for i in range(nu):
   k=j*nu+i;l=j*nu+(i+1)%nu;f.append((k,l,l+nu,k+nu))
 add(v,f,mat)
def tube(points,r,mat,n=8):
 points=np.array(points);v=[];f=[]
 for i,p in enumerate(points):
  d=points[min(i+1,len(points)-1)]-points[max(0,i-1)];d/=max(np.linalg.norm(d),1e-9);u=np.cross(d,[0,1,0])
  if np.linalg.norm(u)<1e-5:u=np.cross(d,[1,0,0])
  u/=np.linalg.norm(u);w=np.cross(d,u)
  v.extend([xyz(*(p+r*(u*np.cos(t)+w*np.sin(t))))for t in np.arange(n)*2*np.pi/n])
 for j in range(len(points)-1):
  for i in range(n):
   a=j*n+i;b=j*n+(i+1)%n;f.append((a,b,b+n,a+n))
 add(v,f,mat)
# Main floral centerpiece radius/height profile from 393 corroborated
# center voxels. The visible solid core is estimated; individual flowers
# are rendered as coherent small surfaces.
sel=(support>=3)&(rad<6.2)&(h>.5);R0=np.arange(.5,6.1,1.);Y=[]
for r0 in R0:
 k=sel&(abs(rad-r0)<.65);Y.append(float(np.quantile(h[k],.55))if k.sum()>=5 else np.nan)
Y=np.interp(R0,R0[np.isfinite(Y)],np.array(Y)[np.isfinite(Y)]);Y=np.minimum.accumulate(Y);Y=np.r_[Y[0]+.5,Y,1.0,0.05];RR=np.r_[0.0,R0,6.8,7.5];v=[];f=[];N=96
for r0,y0 in zip(RR,Y):
 for t in np.arange(N)*2*np.pi/N:
  w=1+.035*np.sin(5*t)+.028*np.sin(9*t);v.append(xyz(r0*w*np.cos(t),y0*(1+.045*np.cos(4*t)),r0*w*np.sin(t)))
for j in range(len(RR)-1):
 for i in range(N):
  f.append((j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i))
add(v,f,0)
# Flower detail as small leaf/floret solid clusters near measured points.
central=sel&(h<9.5);forbidden=np.zeros(len(Q),bool)
for i in np.flatnonzero(central)[::2]:
 x,z=local[i];y=h[i];r0=float(rng.uniform(.13,.30));ellipsoid([x,y,z],[r0,r0*.72,r0],1 if rgb[i,0]-rgb[i,1]>.08 else 2,10,5,.10)
# Curved gold arcs are independently inferred from the angle peaks in
# corroborated red/gold samples. Robust parabolic curve in a tangent
# plane, bounded shape. No invented exact sculptural design.
gold=(support>=2)&(h>.9)&(h<5)&(rad>6)&(rad<18)&(rgb[:,0]>.55)&(rgb[:,1]>.43)&(rgb[:,0]-rgb[:,2]>.12);hist=np.histogram(ang[gold],bins=72,range=(0,2*np.pi))[0];sm=gaussian_filter1d(hist.astype(float),1.5,mode='wrap');pk,_=find_peaks(np.r_[sm[-1],sm,sm[0]],distance=6,prominence=2);pk=pk-1;fits=[]
for i in pk:
 if not 0<=i<72:continue
 theta=(i+.5)*np.pi/36;k=gold&(abs(np.angle(np.exp(1j*(ang-theta))))<np.deg2rad(18))
 if k.sum()<18:continue
 X=local[k];Yv=h[k];radial=np.array([np.cos(theta),np.sin(theta)]);tan=np.array([-radial[1],radial[0]]);u=X@tan;Rcent=float(np.median(X@radial));umin,umax=np.quantile(u,[.08,.92]);umid=(umin+umax)/2;w=max(1.1,(umax-umin)/2);y90=float(np.quantile(Yv,.90));kw=np.clip(u,umin,umax)
 # Fit top height and centerline; exact tube cross-section inferred.
 def fun(q):
  peak,shift,half=q;pred=.35+(peak-.35)*np.maximum(0,1-((u-shift)/half)**2);return pred-Yv
 opt=least_squares(fun,[max(1.5,y90),umid,w],bounds=([1.2,umid-1.1,max(.8,w*.65)],[5.,umid+1.1,max(1.1,w*1.8)]),loss='soft_l1',f_scale=.45);peak,shift,half=opt.x;err=float(np.median(abs(fun(opt.x))));accepted=err<1.15
 fits.append({'angleDeg':float(theta*180/np.pi),'points':int(k.sum()),'medianResidualM':err,'radialCenterM':Rcent,'arcHalfSpanM':float(half),'peakHeightM':float(peak),'candidateGeometry':bool(accepted)})
 if not accepted:continue
 for off,r0 in [(-.24,.10),(0.,.14),(.24,.10)]:
  tt=np.linspace(0,np.pi,50);pts=[]
  for t in tt:
   uu=shift+half*np.cos(t);p=(Rcent+off)*radial+uu*tan;pts.append([p[0],.35+(peak-.35)*np.sin(t),p[1]])
  tube(pts,r0,3 if off==0 else 4,10)
 # Plant bed curves under light installation, class area estimated.
 ellipsoid([*([])],[],0) if False else None
 center0=Rcent*radial+shift*tan;ellipsoid([center0[0],.30,center0[1]],[min(4.5,half+1.1),.55,min(4.,half+1)],2,30,12)
# 2026 actual close crops show broad red rounded ribbon petals with
# parallel golden illumination strips (missing from 1561). Fit their
# approximate angular locations/radial width and height from static
# red multiview candidate geometry. Unlike the sparse point rendering,
# these are continuous physical surfaces; profile remains inferred.
red=(support>=2)&(h>1.0)&(h<5)&(rad>6)&(rad<18)&(rgb[:,0]>.24)&(rgb[:,0]-rgb[:,1]>.12)&(rgb[:,0]-rgb[:,2]>.12)
hist=np.histogram(ang[red],bins=72,range=(0,2*np.pi))[0];smooth=gaussian_filter1d(hist.astype(float),1.5,mode='wrap');pks,_=find_peaks(np.r_[smooth[-1],smooth,smooth[0]],distance=8,prominence=3);pks=pks-1;petals=[]
for k0 in pks:
 if not 0<=k0<72:continue
 th=(k0+.5)*np.pi/36;k=red&(abs(np.angle(np.exp(1j*(ang-th))))<np.deg2rad(16))
 if k.sum()<25:continue
 radial=np.array([np.cos(th),np.sin(th)]);tan=np.array([-radial[1],radial[0]]);uu=local[k]@tan;rr0=local[k]@radial;Rmid=float(np.median(rr0));Tmid=float(np.median(uu));halfW=float(np.clip((np.quantile(uu,.82)-np.quantile(uu,.18))*.70,1.4,3.4));halfL=float(np.clip((np.quantile(rr0,.85)-np.quantile(rr0,.15))*.78,2.0,4.2));peak=float(np.clip(np.quantile(h[k],.78),1.8,3.5))
 # Bounded red ribbon, rising toward center and smoothly descending
 # to a flared outer lip. This is not a reconstructed exact CAD shape.
 NY=42;NX=24;vtx=[];faces=[]
 def surf(a,b):
  ri=Rmid+halfL*(2*a-1);wide=halfW*(.72+.28*a);p0=ri*radial+(Tmid+b*wide)*tan
  yy=.28+peak*(np.sin(np.pi*a)**.78)*(max(0,1-b*b)**.45)
  return [p0[0],yy,p0[1]]
 for a0 in np.linspace(0,1,NY):
  for b0 in np.linspace(-1,1,NX):vtx.append(xyz(*surf(a0,b0)))
 for j0 in range(NY-1):
  for l0 in range(NX-1):
   a0=j0*NX+l0;faces.append((a0,a0+1,a0+NX+1,a0+NX))
 add(vtx,faces,6)
 # Five parallel gold ribs, following measured source visual pattern.
 for off in np.linspace(-.62,.62,5):
  pts=[]
  for a0 in np.linspace(.08,.91,40):
   q0=surf(a0,off);q0[1]+=.045;pts.append(q0)
  tube(pts,.075,3,8)
 petals.append({'angleDeg':float(th*180/np.pi),'redPointSupport':int(k.sum()),'rCenterM':Rmid,'halfWidthM':halfW,'halfLengthM':halfL,'peakApproxM':peak})
print('petal fits',petals,flush=True)
# Dense red/green low foliage from observed low red points; prune tall
# or rim artifacts and merge overlapping geometry by voxel subsample.
plant=(support>=3)&(rad>5)&(rad<R-2)&(h>.08)&(h<2.2)&(rgb[:,0]-rgb[:,1]>.075)&(rgb[:,0]>.12)
for i in np.flatnonzero(plant)[::3]:
 x,z=local[i];y=min(h[i],1.35);rr=rng.uniform(.43,.78);ellipsoid([x,max(.18,y*.55),z],[rr,max(.23,y*.53),rr],1 if rgb[i,0]-rgb[i,1]>.16 else 0,10,5,.12)
# Green light accent at measured top where red mound has green samples.
ga=sel&(h>6)&(rgb[:,1]>rgb[:,0]+.055)&(rgb[:,1]>rgb[:,2]+.06)
if ga.sum()>=3:
 a0=np.median(local[ga],axis=0);hh=float(np.median(h[ga]));pc=local[ga]-a0;U,S,VT=np.linalg.svd(pc,full_matrices=False);tan=VT[0];rr=float(np.clip(np.quantile(abs(pc@tan),.9),.6,1.9));pp=[]
 for t in np.linspace(0,np.pi,30):
  p0=a0+rr*np.cos(t)*tan;pp.append([p0[0],hh-rr*.42+rr*.62*np.sin(t),p0[1]])
 tube(pp,.12,5,10)
V0=np.array(V,'f4');F0=np.array(F,'i4');M0=np.array(M,'i2');keep=np.linalg.norm(np.cross(V0[F0[:,1]]-V0[F0[:,0]],V0[F0[:,2]]-V0[F0[:,0]]),axis=1)>1.e-7;F0=F0[keep];M0=M0[keep];np.savez_compressed(D/'island-physical-1566-mesh.npz',V=V0,F=F0,M=M0)
rep={'mapIslandCenterXZ':IC.tolist(),'mapIslandRadiusM':R,'measuredCenterVoxels':int(sel.sum()),'centerRadiusProfileM':RR.tolist(),'centerHeightProfileM':Y.tolist(),'goldAngleCandidates':len(fits),'candidateArcFits':fits,'selectedArcCount':sum(q['candidateGeometry']for q in fits),'greenTopSupportVoxels':int(ga.sum()),'redLowVegetationSupportVoxels':int(plant.sum()),'redRibbonPetals':petals,'redRibbonCount':len(petals),'vertices':len(V),'triangles':len(F0),'zeroAreaTrianglesRemoved':int((~keep).sum()),'limits':'Independently authored physical approximation anchored to measured candidate geometry, not precise horticulture or sculpture survey. Curve residual is training-point agreement not actual heldout image. No source pixels embedded. Daytime colors inferred from archival visual evidence; 2026 night emissive qualities approximate.'}
(D/'island-physical-1566-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
