"""Actual source-constrained broad paving bands and physical fallback.
Preserve measured old local grade hull and all upper deck/stair/fixture
geometry. Exact rotated scoped subtraction from old generic lower surfaces
only. No certified lower plaza public access or continuous ferry route."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_young_tree_1633.py').read_text();exec(compile(src.split('# Same source-trained crop')[0].replace('signal-tree-crown-actual-1633','signal-tree-crown-setup-1637'),'signal1633setup','exec'));J=p/'journey-expansion-1493';D8=J/'signal-plaza-paving-bands-candidate';O=J/'signal-plaza-paving-bands-actual-1637';O.mkdir(exist_ok=True)
q=json.load(open(D8/'continuous-plaza-geometry-v1-public.json'));a=np.load(D8/'continuous-plaza-geometry-v1-private.npz');V=a['V'];F=a['F'];M=a['M'];U=a['UV'];ST0=a['ST'];orig=np.array(q['originXZ']);s0=np.array(q['directionS_XZ']);t0=np.array(q['directionT_XZ']);rects=[x['bounds']for x in q['candidateRectanglesST']]
# Exact ST-space rectangle union subtraction. Preserve old object local
# transforms, materials and all existing UV layers on surviving faces.
def to_st(v):
 xz=np.array([v[0],-v[1]])-orig;return np.array([np.dot(xz,s0),np.dot(xz,t0)])
def clip_st(o):
 old=o.data
 if not len(old.vertices) or not len(old.polygons):return 0
 uvnames=[x.name for x in old.uv_layers];verts=[];faces=[];mids=[];loopuv=[];changed=0;inv=o.matrix_world.inverted()
 pos=np.array([tuple(o.matrix_world@x.co)for x in old.vertices]);xz=pos[:,[0,1]].copy();xz[:,1]*=-1;st=(xz-orig)@np.array([s0,t0]).T
 for face in old.polygons:
  ids=[old.loops[k].vertex_index for k in face.loop_indices];stf=st[ids];mins=stf.min(0);maxs=stf.max(0);over=[r for r in rects if not(maxs[0]<=r[0] or mins[0]>=r[1] or maxs[1]<=r[2] or mins[1]>=r[3])]
  pp=[(pos[old.loops[k].vertex_index],np.array([list(old.uv_layers[n].data[k].uv)for n in uvnames]).reshape(-1,2))for k in face.loop_indices];parts=[pp]
  for x0,x1,z0,z1 in over:
   cs=[lambda v,x0=x0:to_st(v)[0]-x0,lambda v,x1=x1:x1-to_st(v)[0],lambda v,z0=z0:to_st(v)[1]-z0,lambda v,z1=z1:z1-to_st(v)[1]];new=[]
   for z in parts:
    stp=np.array([to_st(x[0])for x in z]);lo=stp.min(0);hi=stp.max(0)
    if hi[0]<=x0 or lo[0]>=x1 or hi[1]<=z0 or lo[1]>=z1:new.append(z);continue
    inside=z
    for fun in cs:
     if not inside:break
     inside=clip(inside,fun,True)
    if inside:new+=subtract(z,cs);changed+=1
    else:new.append(z)
   parts=new
  for z in parts:
   v=np.array([t[0]for t in z]);ar=sum(np.linalg.norm(np.cross(v[k]-v[0],v[k+1]-v[0]))for k in range(1,len(v)-1))
   if ar<1e-9:continue
   i=len(verts);verts.extend([tuple(inv@Vector(t[0]))for t in z]);faces.append(tuple(range(i,i+len(z))));mids.append(face.material_index);loopuv.extend([t[1]for t in z])
 if changed:
  me=bpy.data.meshes.new(old.name+' scoped plaza1637');me.from_pydata(verts,[],faces);me.update()
  for mt in old.materials:me.materials.append(mt)
  for f,i in zip(me.polygons,mids):f.material_index=i
  for j,n in enumerate(uvnames):
   uv=me.uv_layers.new(name=n)
   for k,z in enumerate(loopuv):uv.data[k].uv=z[j]
  o.data=me
 return changed
cuts={}
for o0 in list(bpy.data.objects):
 if o0.type!='MESH':continue
 if o0.name in ('actual west land underlying existing promenade','extended physical Huangpu water') or o0.name.startswith(('1606 lower-terrace supported patches','1608 inferred local lower stone cell','1626 inferred near-hull visibility skirt','1628 connected texture-supported lower plaza tiles')):
  n=clip_st(o0)
  if n:cuts[o0.name]=n
# Use the actual observed source atlas only in its alpha-supported
# region. Opaque physical stone PBR at metric UV scale elsewhere.
mats=[];atlas=bpy.data.images.load(str(D8/'plaza-observed-dusk-private.png'),check_existing=True)
for m in q['materials']:
 mat=m0('1637 '+m['name'],m['rgb'],m['roughness']);n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');uv=n.new('ShaderNodeUVMap');uv.uv_map='Physical ST repeat';
 def tex(name,cs):
  tx=n.new('ShaderNodeTexImage');im=bpy.data.images.load(str(D8/name),check_existing=True);im.colorspace_settings.name=cs;tx.image=im;tx.extension='REPEAT';l.new(uv.outputs[0],tx.inputs['Vector']);return tx
 b0=tex(m['physicalFallbackColorMap'],'sRGB');h=tex(m['physicalFallbackBumpMap'],'Non-Color');ro=tex(m['physicalFallbackRoughnessMap'],'Non-Color');l.new(b0.outputs[0],bs.inputs['Base Color']);l.new(ro.outputs[0],bs.inputs['Roughness']);bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.011;bump.inputs['Strength'].default_value=.6;l.new(h.outputs[0],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal']);su=n.new('ShaderNodeUVMap');su.uv_map='Observed source atlas';tx=n.new('ShaderNodeTexImage');tx.image=atlas;tx.extension='CLIP';l.new(su.outputs[0],tx.inputs['Vector']);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.95;mx=n.new('ShaderNodeMixShader');l.new(tx.outputs['Alpha'],mx.inputs[0]);l.new(bs.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],n.get('Material Output').inputs[0]);mat.cycles.emission_sampling='NONE';mats.append(mat)
me=bpy.data.meshes.new('1637 continuous paving bands candidate');me.from_pydata([tuple(world(v))for v in V],[],F.tolist());me.update();
for mat in mats:me.materials.append(mat)
me.polygons.foreach_set('material_index',M.astype('i4'));uv=me.uv_layers.new(name='Observed source atlas');uv.data.foreach_set('uv',U.astype('f4').ravel());uv2=me.uv_layers.new(name='Physical ST repeat');uv2.data.foreach_set('uv',(ST0[F]/4.8).astype('f4').ravel());ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob)
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
# Stratified actual floor rays on local new mesh, and preservation of
# previously measured staircase/grade surfaces. Fixtures may be legitimate hits.
from collections import Counter
S=[]
for mid in range(3):
 inds=np.flatnonzero(M==mid)
 for k in inds[np.linspace(0,len(inds)-1,min(35,len(inds))).astype(int)]:
  Q=V[F[k]].mean(0);row=down(Q);row.update({'material':mid,'expectedWorldY':float(Q[1])});S.append(row)
G=[down(Q)for Q in samplesg];stairs=[down(Q)for Q in samplesst];r={'candidateTriangles':len(F),'newPlanAreaM2':q['newMeshAreaExcludingOldMeasuredHullM2'],'sourceTextureAreaM2':q['newSourceSupportedTextureAreaM2'],'physicalFallbackAreaM2':q['newPhysicalFallbackAreaM2'],'scopedOverlapOperations':cuts,'actualNewFloorRays':S,'previousGradeRays':G,'previousStairRays':stairs,'limits':'Source-informed continuous lower plaza candidate, measured outlines plus partially inferred plane outside surveyed local hull. No change to planters/stairs/upper route, no certified lower walk or ferry connection.'};(O/'actual-1637-audit-public.json').write_text(json.dumps(r,indent=2));print('1637',len(F),Counter(x['firstHit']for x in S),Counter(x['firstHit']for x in G),Counter(x['firstHit']for x in stairs),flush=True)
# Old candidate cuts produce many orphan meshes. Free only zero-user mesh
# datablocks; never change the saved base scene, any in-use asset or photo.
import gc
orphans=[m for m in bpy.data.meshes if m.users==0]
for m in orphans:bpy.data.meshes.remove(m)
gc.collect();r['orphanMeshesReleasedBeforePreview']=len(orphans);(O/'actual-1637-audit-public.json').write_text(json.dumps(r,indent=2));print('released orphan meshes',len(orphans),flush=True)
cams=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cases={'source65-plaza':(65,np.array([191.,-5.5,546.8]),850),'source62-stair-view':(62,np.array([191.5,-4.1,518.0]),720)};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);s.render.resolution_x=810;s.render.resolution_y=540;s.cycles.samples=16;s.cycles.adaptive_threshold=.075;s.cycles.use_denoising=False;s.render.use_simplify=True;s.cycles.texture_limit_render='512';rows=[]
for k in keys:
 idx,tar,ff=cases[k];c=cams[idx];fw=tar-c;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*ff/1080;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.filepath=str(O/(k+'.png'));tstart=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':k,'cameraIndex':idx,'actualRender':True,'seconds':time.time()-tstart});r['renders']=rows;(O/'actual-1637-audit-public.json').write_text(json.dumps(r,indent=2))
