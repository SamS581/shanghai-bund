"""Candidate-only exact cut of legacy east-bank walkway under four
lower Fudu polygons. Preserve original material/UV and outside
triangles; retest actual support. Does not establish real grade."""
import bpy,json,numpy as np,math,time,sys,ctypes as ct
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_fudu_public_route_candidates_1620.py').read_text()
pre,post=src.split('# Actual geometry floor rays',1)
exec(compile(pre.replace("fudu-actual-1620","fudu-actual-1623"),'fudu1620_setup','exec'))
# Reuse robust GEOS C bindings; load exact candidate polygon union only.
s2=(p/'clip_fudu_mapped_terrain_1618.py').read_text()
exec(compile(s2.split('# Discrete bbox filter')[0].replace("O=D/'clip-1618'","O=D/'clip-1618'"),'geos_union','exec'))
# The standalone clip helper uses p,D,O names. Restore actual output
# after GEOS definitions, and limit runtime edit to identified walkway.
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D2=J/'pudong-fudu-waterfront-ground-candidate';O=J/'fudu-actual-1623';O.mkdir(exist_ok=True)
fixes=[]
for obj_name in ['actual far east bank walk strip','Southern land from actual map']:
 obj=bpy.data.objects.get(obj_name);assert obj and obj.type=='MESH'
 old=obj.data;old.calc_loop_triangles();Vw=np.array([tuple(obj.matrix_world@v.co)for v in old.vertices]);F0=np.array([list(t.vertices)for t in old.loop_triangles]);M0=np.array([t.material_index for t in old.loop_triangles]);loop0=np.array([list(t.loops) for t in old.loop_triangles]);uvnames=[u.name for u in old.uv_layers];uvall=np.array([[tuple(u.data[k].uv)for k in range(len(old.loops))]for u in old.uv_layers],dtype='f4') if uvnames else np.zeros((0,len(old.loops),2),'f4')
 verts=[];faces=[];mids=[];uvs=[];cut=0;clip_area=0.;fail=[]
 for i,ids in enumerate(F0):
  V0=Vw[ids];orig=V0[:,[0,1]].copy();orig[:,1]*=-1;mk=M0[i]
  # Only projected nondegenerate triangles that may overlap one of four polygons.
  bbox=any((orig.max(0)>=z.min(0)).all()and(orig.min(0)<=z.max(0)).all()for z in polys);det=np.linalg.det(np.c_[orig,np.ones(3)])
  arrs=[orig];interp=False
  if bbox and abs(det)>1e-10 and max(V0[:,2])>-3.82:
   tri0=polygon(orig)
   if intersection(h,tri0,mask_union):
    oa=measure(tri0);d0=difference(h,tri0,mask_union);na=measure(d0)
    if oa-na>1e-7:
     arrs=[]
     for comp in components(d0):
      if measure(comp)<1e-7:continue
      tt=triang(h,comp)
      if not tt:fail.append(i);continue
      for t in components(tt):
       r=coords(t)
       if len(r)!=3:fail.append(i);continue
       if measure(t)>1e-7:arrs.append(r)
      destroy(h,tt)
     total=sum(abs((r[1,0]-r[0,0])*(r[2,1]-r[0,1])-(r[1,1]-r[0,1])*(r[2,0]-r[0,0]))*.5 for r in arrs)
     if abs(total-na)>max(2e-5,na*1e-5):fail.append(i);arrs=[orig]
     else:cut+=1;clip_area+=oa-na;interp=True
    destroy(h,d0)
   destroy(h,tri0)
  for arr in arrs:
   if not interp:
    pos=V0;U0=np.stack([uvall[j,loop0[i]]for j in range(len(uvnames))],axis=1)if uvnames else np.zeros((3,0,2),'f4')
   else:
    bary=np.c_[arr,np.ones(3)]@np.linalg.inv(np.c_[orig,np.ones(3)]);pos=bary@V0;U0=np.stack([bary@uvall[j,loop0[i]]for j in range(len(uvnames))],axis=1)if uvnames else np.zeros((3,0,2),'f4')
    # preserve original triangle winding
    if np.dot(np.cross(pos[1]-pos[0],pos[2]-pos[0]),np.cross(V0[1]-V0[0],V0[2]-V0[0]))<0:pos=pos[[0,2,1]];U0=U0[[0,2,1]]
   k=len(verts);inv=obj.matrix_world.inverted();verts.extend([tuple(inv@Vector(v))for v in pos]);faces.append([k,k+1,k+2]);mids.append(mk);uvs.extend(U0)
 assert not fail,fail
 me=bpy.data.meshes.new(old.name+' scoped1623');me.from_pydata(verts,[],faces);me.update()
 for mat in old.materials:me.materials.append(mat)
 me.polygons.foreach_set('material_index',np.array(mids,'i4'))
 for j,n in enumerate(uvnames):
  u=me.uv_layers.new(name=n);u.data.foreach_set('uv',np.asarray(uvs,'f4')[:,j,:].ravel())
 obj.data=me
 fixes.append({'legacyObject':obj.name,'oldTriangleCount':len(F0),'cutFaces':cut,'removedAreaM2':clip_area,'newTriangleCount':len(faces),'preservedUVLayers':uvnames})
destroy(h,mask_union);destroy_reader(h,reader);finish(h)
fix={'scope':'Exact intersection with four candidate lower masks in two individually identified obstructing land layers; preserve exterior triangles, affine height and UV. Not surveyed grade or access.', 'cuts':fixes}
(O/'bank-cut-1623-public.json').write_text(json.dumps(fix,indent=2));print(fix,flush=True)
# Execute same actual floor-ray checks and chosen views after correction.
# a was overwritten by GEOS helper with same lower-platform report.
exec(compile('# Actual geometry floor rays'+post,'fudu_audit_and_render','exec'))
