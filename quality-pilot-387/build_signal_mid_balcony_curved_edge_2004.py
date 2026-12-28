"""Reversible diagnostic source-shaped upper deck edge. Clip ONLY local deck
polygons riverward of source-recovered front curb; keep both original UV
layers and all unrelated faces/materials. Add inferred vertical retaining
face at measured local guard boundary. This is a geometry experiment:
exact deck extent and end topology require independent views and walking
clearance before selection. No navigation or source captures changed."""
import bpy,numpy as np,math,json,runpy,bmesh,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build_edge():
 panel=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_curved_rail_panel_2004.py'));report=panel['build_panel']()
 s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();deck=bpy.data.objects['1656 upper path scoped to fitted landward edge'];m=deck.data
 assert not m.has_custom_normals,'Need custom normals preservation'
 uvnames=[x.name for x in m.uv_layers];assert uvnames==['upper metric source UV','Native source tile UV']
 fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text());W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
 A,B,C=[W(fit[k]['point'])for k in ('leftCurveStart','lowerLeftCurveEnd','lowerRightEnd')];pier=bpy.data.objects['1743 D grounded pier'];bb=np.asarray([tuple(pier.matrix_world@Vector(v))for v in pier.bound_box]);D=np.array([bb[:,0].max()-.11,bb[:,1].min()+.09,A[2]],np.float64)
 t0=A-D;t0[2]=0;t0/=np.linalg.norm(t0);t1=C-B;t1[2]=0;t1/=np.linalg.norm(t1);p1=A+t0*.36;p2=B-t1*.36;p1[2]=A[2]-.03;p2[2]=B[2]+.03;TT=np.linspace(0,1,25)
 curve=np.array([(1-t)**3*A+3*(1-t)**2*t*p1+3*(1-t)*t*t*p2+t**3*B for t in TT]);line0=np.linspace(D,A,12)[:-1];line1=np.linspace(B,C,30)[1:];top=np.vstack([line0,curve,line1])
 # Use fitted curb center plus slight riverward width, retaining source local
 # curb footing. End ramps are explicitly inferred connection to prior edge.
 path=[(515.35,211.08)]
 for p in top: 
  station=-p[1]
  if station<=path[-1][0]+1e-5:continue
  path.append((float(station),float(p[0]+.16)))
 path.append((523.55,213.03));path=np.asarray(path)
 assert np.all(np.diff(path[:,0])>0)
 # Actual deck support heights sampled immediately landward of contour,
 # before clipping. At transitions use old/slightly landward deck rays.
 Z=[]
 for station,x in path:
  found=None
  for shift in (.25,.45,.75,1.15):
   loc=Vector((x-shift,-station,0.5))
   for _ in range(25):
    hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
    if not hit:break
    if n.z>.65 and o.name==deck.name:found=float(l.z);break
    loc=l+Vector((0,0,-.015))
   if found is not None:break
  assert found is not None,('no contour support',station)
  Z.append(found)
 VV=[tuple(v.co)for v in m.vertices];world=np.array([tuple(deck.matrix_world@v.co)for v in m.vertices],np.float64);inv=deck.matrix_world.inverted()
 oldfaces=[];newfaces=[];removed=0;clipped=0;split_count=0;cutArea=0.;uvdata=[np.array([tuple(x.uv)for x in lay.data],np.float64)for lay in m.uv_layers]
 def area(P):
  a=np.asarray([v[0][:2]for v in P]);return abs(float(np.dot(a[:,0],np.roll(a[:,1],-1))-np.dot(a[:,1],np.roll(a[:,0],-1))))*.5
 def clip(poly,fn):
  if not poly:return []
  out=[];a=poly[-1];da=fn(a[0])
  for b in poly:
   db=fn(b[0]);ina=da>=-1.e-8;inb=db>=-1.e-8
   if ina!=inb:
    t=da/(da-db);out.append((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),None))
   if inb:out.append(b)
   a,da=b,db
  return out
 def append(poly,mat,sm):
  if len(poly)<3 or area(poly)<1e-9:return
  ids=[];uv=[]
  for p,t,ix in poly:
   if ix is None:ix=len(VV);VV.append(tuple(inv@Vector(p)))
   ids.append(ix);uv.append(t)
  newfaces.append((ids,mat,sm,uv))
 for f in m.polygons:
  P=[(world[ix],np.array([uvdata[k][li]for k in range(len(uvnames))]),int(ix))for ix,li in zip(f.vertices,f.loop_indices)]
  xy=np.array([p[0][:2]for p in P]);ss=-xy[:,1];xmin,xmax=xy[:,0].min(),xy[:,0].max();lo,hi=ss.min(),ss.max();a0=area(P)
  if hi<path[0,0] or lo>path[-1,0] or xmax<path[:,1].min()-.01 or a0<1.e-9:
   append(P,f.material_index,f.use_smooth);continue
  # If wholly inside landward side (allow tiny epsilon), preserve original face exactly.
  testx=np.interp(ss,path[:,0],path[:,1]);outside=(ss<path[0,0])|(ss>path[-1,0]);
  if np.all(outside|(xy[:,0]<=testx+1e-7)) and (hi-lo)<.5:
   append(P,f.material_index,f.use_smooth);continue
  pieces=[]
  p=clip(P,lambda x:path[0,0]+x[1]); 
  if len(p)>=3:pieces.append(p)
  for (a,x0),(b,x1) in zip(path[:-1],path[1:]):
   if hi<a or lo>b:continue
   p=clip(P,lambda x:-x[1]-a);p=clip(p,lambda x:b+x[1])
   if len(p)<3:continue
   k=(x1-x0)/(b-a);p=clip(p,lambda x:x0+k*(-x[1]-a)-x[0])
   if len(p)>=3:pieces.append(p)
  p=clip(P,lambda x:-x[1]-path[-1,0])
  if len(p)>=3:pieces.append(p)
  a1=sum(area(p)for p in pieces)
  if a1>a0+.0001:raise RuntimeError(('area increase',f.index,a0,a1))
  diff=max(0.,a0-a1)
  if diff<1e-8:append(P,f.material_index,f.use_smooth);continue
  cutArea+=diff
  if not pieces:removed+=1
  else:
   clipped+=1
   for p in pieces:append(p,f.material_index,f.use_smooth);split_count+=1
 assert 0<cutArea<60,cutArea
 nm=bpy.data.meshes.new('2004 local source-recovered deck edge clipped');nm.from_pydata(VV,[],[a[0]for a in newfaces]);nm.update()
 for mat in m.materials:nm.materials.append(mat)
 for uv in uvnames:nm.uv_layers.new(name=uv)
 for p,(_,mi,sm,uvs) in zip(nm.polygons,newfaces):
  p.material_index=mi;p.use_smooth=sm
  for j,li in enumerate(p.loop_indices):
   for k in range(len(uvnames)):nm.uv_layers[k].data[li].uv=uvs[j][k]
 deck.data=nm
 # Replace local old retaining wall sheets only, preserving other old wall/guard sections.
 old=bpy.data.objects['1651 retaining edges and inferred non-notch guard']
 # After earlier guard cleanup polygon indices have shifted; find wall polygons by exact
 # material and bounds within observed cut span, not stale face indices.
 ov=np.asarray([tuple(old.matrix_world@v.co)for v in old.data.vertices]);fids=[]
 for f in old.data.polygons:
  if 'retaining wall'in old.data.materials[f.material_index].name:
   a=ov[list(f.vertices)];ss=-a[:,1]
   if ss.min()>=517.61 and ss.max()<=523.29 and a[:,0].min()>210.9:fids.append(f.index)
 bm=bmesh.new();bm.from_mesh(old.data);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in fids],context='FACES');bm.to_mesh(old.data);bm.free();old.data.update()
 # Inferred vertical edge, same prior granite material, connected to existing
 # lower base at old modeled retaining height. No new walking floor/route.
 V=[];F=[]
 for (station,x),z in zip(path,Z):V.extend([(x,-station,z-.004),(x,-station,-6.47)])
 for i in range(len(path)-1):F.append((2*i,2*i+1,2*i+3,2*i+2))
 wm=bpy.data.meshes.new('2004 new local retaining edge mesh');wm.from_pydata(V,[],F);wm.update();wo=bpy.data.objects.new('2004 inferred local curved retaining edge diagnostic',wm);s.collection.objects.link(wo);wm.materials.append(bpy.data.materials['1651 inferred retaining wall pale granite'])
 bpy.context.view_layer.update()
 return {**report,'localDeckAreaRemovedM2':float(cutArea),'fullyRemovedDeckFaces':removed,'clippedDeckFaces':clipped,'replacementDeckPieces':split_count,'deckUvLayersPreserved':uvnames,'localOldRetainingFacesRemoved':len(fids),'newRetainingFaces':len(F),'contourDeckSupportRays':len(Z),'limits':'Diagnostic source-shaped clipping with original deck UV layers; actual front guard measured, rear sign/line source-derived, endpoint transitions and depth inferred. Routes not changed. Validate actual views before selection.'}
if __name__=='__main__':
 report=build_edge();print(json.dumps(report),flush=True);(R/'mid-balcony-curved-edge-trial-public.json').write_text(json.dumps(report,indent=2))
