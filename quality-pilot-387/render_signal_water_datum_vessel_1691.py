"""Investigate photographic water datum conflict; isolated actual visual
test of moored sightseeing vessel and adjacent dock as shoreline scenery.
No boating interaction, access, ferry journey, or navigation. Current
selected water elevation is not modified in the selected build.
"""
import bpy,bmesh,numpy as np,json,time
from mathutils import Vector
from pathlib import Path
from collections import Counter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-moored-vessel-candidate-1691';O=J/'signal-water-datum-scene-1691';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return np.array([float(v[0]),float(v[2]),-float(v[1])])
terrain=bpy.data.objects['1656 continuous graded mapped terrain'];me=terrain.data;idx=next(i for i,m in enumerate(me.materials)if m and 'Huangpu' in m.name);mwater=me.materials[idx]
# Extract only faces assigned exact selected water material. Keep original
# land, roadway, promenade textures and all other mesh geometry unchanged.
v=np.array([tuple(terrain.matrix_world@q.co)for q in me.vertices]);faces=[tuple(p.vertices)for p in me.polygons if p.material_index==idx];assert len(faces)>0
ids=np.unique([k for ff in faces for k in ff]);report={'priorWaterMaterial':mwater.name,'waterFaces':len(faces),'priorWaterElevationRange':v[ids,2].min().item(), 'priorWaterElevationMax':v[ids,2].max().item()}
g=json.load(open(A/'geometry-public.json'));target=float(g['estimatedPhotoWaterY']);report['trialWaterElevationY']=target
mp={int(k):i for i,k in enumerate(ids)};vn=v[ids].copy();vn[:,2]=target;fn=[tuple(mp[k]for k in ff)for ff in faces]
wm=bpy.data.meshes.new('1691 extracted physical lower water trial');wm.from_pydata(vn.tolist(),[],fn);wm.update();wm.materials.append(mwater);wo=bpy.data.objects.new('1691 separate physical trial water datum',wm);s.collection.objects.link(wo)
# Original water mesh faces removed only in trial copy, preserve land UVs.
bm=bmesh.new();bm.from_mesh(me);drop=[f for f in bm.faces if f.material_index==idx];bmesh.ops.delete(bm,geom=drop,context='FACES_ONLY');bm.to_mesh(me);bm.free();me.update()
# Add only visible vertical backing at actual old water perimeter where
# lowering would expose sky below the former level. Match existing bank
# outline exactly; new vertical depth is explicitly inferred, not survey.
edge=Counter(tuple(sorted((a,b)))for ff in faces for a,b in zip(ff,ff[1:]+ff[:1]));bv=[];bf=[]
C0=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))['actualWalkingHeightCameraXYZ'];c0=np.array(C0);origin=world(c0)
# Ignore artificial distant external bounds; include shoreline edges
# within 1800m horizontal of walk station, no east-side walk expansion.
for (a,b),count in edge.items():
 if count!=1:continue
 q=v[a];r=v[b]
 if np.linalg.norm(((q+r)*.5)[:2]-np.array(origin)[:2])>1800:continue
 if np.linalg.norm(q[:2]-r[:2])>60:continue
 z0=q.copy();z1=r.copy();z0[2]=z1[2]=target;k=len(bv);bv.extend([q.tolist(),r.tolist(),z1.tolist(),z0.tolist()]);bf.extend([(k,k+1,k+2),(k,k+2,k+3)])
m=bpy.data.materials.new('1691 inferred submerged-bank vertical backing');m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(.24,.26,.24,1);b.inputs['Roughness'].default_value=.87
if bf:
 mm=bpy.data.meshes.new('1691 lower water shoreline backing');mm.from_pydata(bv,[],bf);mm.materials.append(m);mm.update();oo=bpy.data.objects.new('1691 inferred bank wall below prior water elevation',mm);s.collection.objects.link(oo)
report['inferredBackingTriangles']=len(bf)
# Observed approximate boat and dock as static scene objects; real identity,
# lower hull and contact line uncertain. No routes or interactive controls.
matlist=[]
for q in json.load(open(A/'materials-public.json'))['materials']:
 mat=bpy.data.materials.new('1691 static scenic '+q['name']);mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*q['baseColor'],1);p.inputs['Roughness'].default_value=q['roughness'];p.inputs['Metallic'].default_value=q['metallic'];p.inputs['Emission Color'].default_value=(*q['baseColor'],1);p.inputs['Emission Strength'].default_value=q['emissionStrength'];mat.cycles.emission_sampling='NONE';matlist.append(mat)
objects=[]
for fn,name in [('signal-moored-excursion-vessel-measured-datum.npz','1691 observed moored sightseeing vessel visual-only'),('signal-near-floating-dock-measured-datum.npz','1691 observed adjacent private dock visual-only')]:
 d=np.load(A/fn);V,F=d['V'],d['F'];m=bpy.data.meshes.new(name);m.from_pydata([tuple(world(v))for v in V],[],F.tolist());m.update()
 for q in matlist:m.materials.append(q)
 m.polygons.foreach_set('material_index',d['M'].astype('i4'));uv=m.uv_layers.new(name='Surface UV');uv.data.foreach_set('uv',d['UV'].astype('f4').ravel());o=bpy.data.objects.new(name,m);s.collection.objects.link(o);objects.append({'name':name,'triangles':len(F)})
report['scenicObjects']=objects;report['limits']='Measured-datum boat/dock and lower modeled water trial; static scenic geometry only. Precise tide, lower hull and dock water-contact remain uncertain; inferred vertical backing. No ferry trip, routes, navigation or accessibility claim. Current selected water datum is not changed until actual validation.'
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-vessel-water-datum-trial-1691.blend'));(O/'water-datum-render-public.json').write_text(json.dumps(report,indent=2))
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));delta=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';hidden=[]
for o in s.objects:
 if o.type=='MESH' and not o.hide_render and o.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):
  o.hide_render=True;hidden.append(o)
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=8;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
report['actualPreviewViews']=[]
for label,c in [('source65',C[65]),('source70',C[70]),('source62',C[62]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'{label}-datum-vessel-preview.png');st=time.time();bpy.ops.render.render(write_still=True);report['actualPreviewViews'].append({'view':label,'seconds':time.time()-st});(O/'water-datum-render-public.json').write_text(json.dumps(report,indent=2))
