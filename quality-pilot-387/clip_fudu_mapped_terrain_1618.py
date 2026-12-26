"""Exact polygon difference of existing broad terrain under the four
disconnected Fudu waterfront candidate platforms. GEOS C API via ctypes;
preserve per-face material and barycentric heights. No new route join."""
import ctypes as ct,ctypes.util,json,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent/'journey-expansion-1493';D=p/'pudong-fudu-waterfront-ground-candidate';O=D/'clip-1618';O.mkdir(exist_ok=True)
a=json.load(open(D/'fudu-waterfront-ground-public.json'));B=np.load(p/'elevated-city-1506/elevated-terrain-1510-mesh.npz');V=B['V'];F=B['F'].astype('i4');M=B['M'].astype('i4');sceneYXZ=V[F]
g=ct.CDLL(ctypes.util.find_library('geos_c'));P=ct.c_void_p;I=ct.c_int;U=ct.c_uint;DB=ct.c_double
def bind(n,rest,*args):
 f=getattr(g,n);f.restype=rest;f.argtypes=list(args);return f
init=bind('GEOS_init_r',P);h=init();finish=bind('GEOS_finish_r',None,P)
reader=bind('GEOSWKTReader_create_r',P,P)(h);read=bind('GEOSWKTReader_read_r',P,P,P,ct.c_char_p)
destroy=bind('GEOSGeom_destroy_r',None,P,P);destroy_reader=bind('GEOSWKTReader_destroy_r',None,P,P)
valid=bind('GEOSisValid_r',ct.c_byte,P,P);makevalid=bind('GEOSMakeValid_r',P,P,P);intersection=bind('GEOSIntersects_r',ct.c_byte,P,P,P);difference=bind('GEOSDifference_r',P,P,P,P);union=bind('GEOSUnion_r',P,P,P,P);area=bind('GEOSArea_r',I,P,P,ct.POINTER(DB));is_empty=bind('GEOSisEmpty_r',ct.c_byte,P,P);triang=bind('GEOSConstrainedDelaunayTriangulation_r',P,P,P);typ=bind('GEOSGeomTypeId_r',I,P,P);num=bind('GEOSGetNumGeometries_r',I,P,P);sub=bind('GEOSGetGeometryN_r',P,P,P,I);ring=bind('GEOSGetExteriorRing_r',P,P,P);seq=bind('GEOSGeom_getCoordSeq_r',P,P,P);size=bind('GEOSCoordSeq_getSize_r',I,P,P,ct.POINTER(U));getx=bind('GEOSCoordSeq_getX_r',I,P,P,U,ct.POINTER(DB));gety=bind('GEOSCoordSeq_getY_r',I,P,P,U,ct.POINTER(DB))
def polygon(x):
 x=np.asarray(x,float)
 if np.linalg.norm(x[0]-x[-1])>1e-9:x=np.vstack([x,x[0]])
 w='POLYGON (('+','.join(f'{u:.9f} {v:.9f}' for u,v in x)+'))';r=read(h,reader,w.encode());assert r
 if not valid(h,r):
  z=makevalid(h,r);destroy(h,r);r=z;assert r
 return r
def measure(geometry):
 q=DB();assert area(h,geometry,ct.byref(q));return q.value
def components(z):
 if not z or is_empty(h,z):return
 if typ(h,z)==3:yield z
 elif typ(h,z) in (6,7):
  for i in range(num(h,z)):yield from components(sub(h,z,i))
def coords(z):
 s=seq(h,ring(h,z));n=U();assert size(h,s,ct.byref(n));arr=[]
 for j in range(n.value-1):
  x=DB();y=DB();getx(h,s,j,ct.byref(x));gety(h,s,j,ct.byref(y));arr.append([x.value,y.value])
 return np.array(arr)
polys=[np.array(i['clipLegacyTerrainPolygonXZ']) for i in a['disconnectedIntervals']]
mask_union=polygon(polys[0])
for poly in polys[1:]:
 g1=polygon(poly);z=union(h,mask_union,g1);assert z;destroy(h,mask_union);destroy(h,g1);mask_union=z
# Discrete bbox filter restricts only possible overlap.
xz=sceneYXZ[:,:,[0,2]];lo=xz.min(1);hi=xz.max(1);candidate=np.zeros(len(F),bool)
for poly in polys:candidate|=((hi>=poly.min(0))&(lo<=poly.max(0))).all(1)
candidate &= (sceneYXZ[:,:,1].max(1)>-3.80) & (M!=1)
removed=np.zeros(len(F),bool);added_v=[];added_f=[];added_m=[];cuts=0;raw_area=0.;out_area=0.;fail=[]
for i in np.flatnonzero(candidate):
 orig=xz[i]
 tri0=polygon(orig)
 if not intersection(h,tri0,mask_union):destroy(h,tri0);continue
 old_area=measure(tri0);z=difference(h,tri0,mask_union);assert z
 new_area=measure(z)
 if old_area-new_area<1e-7:destroy(h,z);destroy(h,tri0);continue
 # Only actual intersection, plus preserve existing material and height.
 newparts=[]
 for comp in components(z):
  if measure(comp)<1e-7:continue
  tt=triang(h,comp)
  if not tt:fail.append(int(i));continue
  for t in components(tt):
   arr=coords(t)
   if len(arr)!=3:fail.append(int(i));continue
   if measure(t)>1e-7:newparts.append(arr)
  destroy(h,tt)
 # Check difference area vs triangulated polygons; if failure, don't cut.
 total=sum(abs(np.cross(arr[1]-arr[0],arr[2]-arr[0]))/2 for arr in newparts)
 if abs(total-new_area)>max(2e-5,new_area*1e-5):fail.append(int(i));destroy(h,z);destroy(h,tri0);continue
 # Plane Y fitted exactly on original triangle, unaffected coordinates unchanged.
 coeff=np.linalg.solve(np.c_[orig,np.ones(3)],sceneYXZ[i,:,1])
 for arr in newparts:
  ys=np.c_[arr,np.ones(3)]@coeff;ix=len(added_v);added_v.extend(np.c_[arr[:,0],ys,arr[:,1]].tolist());added_f.append([ix,ix+1,ix+2]);added_m.append(int(M[i]))
 removed[i]=True;raw_area+=old_area;out_area+=new_area;cuts+=1;destroy(h,z);destroy(h,tri0)
assert not fail,fail
vertices=np.vstack([V,np.asarray(added_v,dtype='f4').reshape(-1,3)])
faces=np.vstack([F[~removed],np.asarray(added_f,'i4').reshape(-1,3)+len(V)])
mids=np.r_[M[~removed],np.asarray(added_m,'i4')]
np.savez_compressed(O/'fudu-terrain-exact-difference.npz',V=vertices,F=faces,M=mids)
rep={'originalFaces':len(F),'bboxCandidates':int(candidate.sum()),'facesCut':int(removed.sum()),'newClippedTriangles':len(added_f),'outputFaces':len(faces),'originalIntersectionFaceAreaM2':raw_area,'retainedFromCutFaceAreaM2':out_area,'removedTerrainAreaM2':raw_area-out_area,'unionPlatformAreaM2':measure(mask_union),'failureCount':len(fail),'materialIDsPreserved':True,'scope':'Only actual difference inside four candidate polygons on overlapping old land, road or green layers above candidate floor; values cumulative across layers, water excluded; terrain material and affine face elevations unchanged outside cut. No real-world survey, access or continuity assertion.'}
(O/'terrain-difference-public.json').write_text(json.dumps(rep,indent=2));print(rep);destroy(h,mask_union);destroy_reader(h,reader);finish(h)
