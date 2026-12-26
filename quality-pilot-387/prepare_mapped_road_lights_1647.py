"""Candidate aggregate night road illumination indexed to actual Overture
road centrelines. Lamp placements/heads/spacing and pools inferred, not
surveyed real streetlights or exact current illumination."""
from pathlib import Path
import numpy as np,json,struct,pyarrow.parquet as pq,math
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';E=J/'elevated-city-1506';O=J/'night-mapped-road-lights-1647';O.mkdir(exist_ok=True);G=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];R=pq.read_table(E/'segment-20261216.parquet',columns=['id','class','subtype','geometry']).to_pylist();V=[];F=[];M=[];seen=set();segments=set();classes={}
# WKB line-string parser, only planar 2D actual road centreline features.
for r in R:
 if r['subtype']!='road' or r['class']not in ['trunk','primary','secondary','tertiary']:continue
 b=r['geometry'];endian='<'if b[0]==1 else '>';typ,n=struct.unpack_from(endian+'II',b,1)
 if typ!=2:continue
 pts=np.frombuffer(b,offset=9,count=2*n,dtype=endian+'f8').reshape(-1,2);X=np.c_[ (pts[:,0]-G['lon'])*G['metersPerDegLon'],(G['lat']-pts[:,1])*G['metersPerDegLat']];delta=np.diff(X,axis=0);ds=np.linalg.norm(delta,axis=1);s=np.r_[0,np.cumsum(ds)];length=s[-1]
 if length<12:continue
 for d in np.arange(9,length,22.):
  i=np.searchsorted(s,d)-1;i=min(i,len(ds)-1)
  if ds[i]<1e-6:continue
  t=(d-s[i])/ds[i];c=X[i]+delta[i]*t
  if not (300<c[0]<1600 and -750<c[1]<730):continue
  u=delta[i]/ds[i];v=np.array([-u[1],u[0]]);width=5.5 if r['class'] in ('primary','trunk')else 3.65
  for sign in (-1,1):
   pp=c+sign*v*width;k=tuple(np.rint(pp/5).astype(int));
   if k in seen:continue
   seen.add(k);segments.add(r['id']);classes[r['class']]=classes.get(r['class'],0)+1
   # A small stylized high-intensity lamp head (not a mapped light pole).
   # A separate soft-edged lighting pool lies over mapped pavement; no
   # actual collision/ground claim. Terrain road grade approx -3.40m.
   x,z=pp;idx=len(V);rr=.22;yy=2.1;V.extend([[x-rr,yy,z],[x,yy,z-rr],[x+rr,yy,z],[x,yy,z+rr],[x,yy-.14,z],[x,yy+.14,z]]);F.extend([[idx+a,idx+b,idx+c]for a,b,c in [(0,1,4),(1,2,4),(2,3,4),(3,0,4),(0,5,1),(1,5,2),(2,5,3),(3,5,0)]]);M.extend([0]*8)
   # small aggregate amber pool, projected along the observed road area
   # (not literal image texture), near centreline rather than private parcel.
   c0=c+sign*v*min(2.3,width*.55);i0=len(V);V.append([c0[0],-3.356,c0[1]]);N=10
   for k0 in range(N):a=k0*2*math.pi/N;v0=c0+u*(4.*math.cos(a))+v*(1.45*math.sin(a));V.append([v0[0],-3.356,v0[1]])
   for k0 in range(N):F.append([i0,i0+1+(k0+1)%N,i0+1+k0]);M.append(1)
np.savez_compressed(O/'mapped-road-lights-candidate.npz',V=np.array(V,'f4'),F=np.array(F,'i4'),M=np.array(M,'i4'));rep={'mappedRoadSegmentCount':len(segments),'inferredLampHeads':len(seen),'classes':classes,'geometryTriangles':len(F),'roadSpacingHypothesisM':22,'gradeHypothesisY':-3.4,'boundsXZ':[300,1600,-750,730],'limits':'Actual mapped road centerlines from Overture; lamp heads and soft ground illumination positions, approximate heights/spacing, intensity and shading are author-inferred historical visual aids, not certified current streetlight installation, road elevation, or walkable area.'};(O/'road-lights-public.json').write_text(json.dumps(rep,indent=2));print(rep)
