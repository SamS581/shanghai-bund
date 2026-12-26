"""Actual fixed whole-photo holdout and translated eye-height renders of
native-source-informed grouped aperture facade on the isolated Bund Center
body; no source imagery projected, no edits outside exact 873 object scope."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493'
A=J/'signal-bund-center-structure-candidate-1719'
B=J/'signal-bund-center-large-aperture-candidate-1735'
O=J/'signal-bund-large-aperture-render-1736';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;r=json.load(open(A/'bund-body-alignment-public.json'));ag=json.load(open(B/'large-aperture-facade-aggregate-public.json'))
tr=r['transformBlenderXY'];cx,cy=tr['center'];dx,dy=tr['shift'];k=tr['scale'];aff=Matrix(((k,0,0,cx*(1-k)+dx),(0,k,0,cy*(1-k)+dy),(0,0,1,0),(0,0,0,1)))
objs=[bpy.data.objects[n]for n in r['modifiedObjects']];old={o.name:o.matrix_world.copy()for o in objs};assert len(objs)==16
for o in objs:o.matrix_world=aff@old[o.name]
bpy.context.view_layer.update()
def material(name,rgb,rough,metal=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;m.cycles.emission_sampling='NONE';return m
stone=material('1736 source-informed pale stone aperture structure',[.43,.43,.45],.62);glass=material('1736 dark recessed cool glass',[.085,.10,.13],.29,.12)
# Disable just the six obsolete relief shells; old core and crown remain, with pale physical stone on small exposed core strips.
hidden=[]
for name in ag['disableExistingReliefObjects']:
 o=bpy.data.objects[name];assert o in objs;o.hide_render=True;hidden.append(name)
assert len(hidden)==6
for o in objs:
 if o.name in hidden:continue
 if o.data.users>1:o.data=o.data.copy()
 for i,m in enumerate(list(o.data.materials)):
  if m is not None:o.data.materials[i]=stone
D=np.load(B/'large-aperture-facade-private.npz');ts=D['triangles'];mid=D['material'];assert len(ts)==len(mid)==2*ag['candidateFaces'];assert np.all((mid==0)|(mid==1))
V=ts.reshape(-1,3)
# Weld coincident vertices for stable normals and shared edges while preserving exact planes.
v,inv=np.unique(np.round(V,5),axis=0,return_inverse=True);f=inv.reshape(-1,3)
area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
assert np.all(area>1e-8),int(np.count_nonzero(area<=1e-8))
me=bpy.data.meshes.new('1736 native-source grouped facade with recessed panes');me.from_pydata(v.tolist(),[],f.tolist());me.materials.append(stone);me.materials.append(glass);me.update()
for p,i in zip(me.polygons,mid):p.material_index=int(i)
o=bpy.data.objects.new('1736 Bund Center grouped independent physical openings',me);s.collection.objects.link(o)
rep={'limits':'Source-informed approximate visible aperture rhythm and distinct grouped dark vertical slots from six native training panoramas. Entire underlying silhouette affine fitted on training, source-facing apertures are approximate and rear patterns inferred. No crown/collar correction, source textures, geometry outside 16 scoped body objects, or surveyed actual story count.','hiddenOldReliefObjects':hidden,'bodyObjectsAdjusted':len(objs),'newTriangles':len(f),'weldedVertices':len(v),'glazingTriangles':int((mid==1).sum()),'actualViews':[]}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))}
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'bund-large-aperture-render-public.json').write_text(json.dumps(rep,indent=2))
for label,i,crop in [('reserve2','2248926842645933',[160,265,290,435]),('reserve3','1778329123243485',[70,235,195,385])]:
 q=rows[i];assert q['role']=='appearance-reserve';cam.location=w(q['candidateCameraLocalM']);cam.rotation_euler=(w([153,16,500])-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*410/800;s.render.resolution_x=800;s.render.resolution_y=650;x0,y0,x1,y1=crop;s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=(650-y1)/650;s.render.border_max_y=(650-y0)/650;render(label+'-grouped-openings')
s.render.use_border=False;s.render.use_crop_to_border=False;cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));C=np.array(cfg['actualWalkingHeightCameraXYZ']);cam.location=w(C);cam.rotation_euler=w([-25.,-2.,5.]).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-upper-west')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-bund-large-aperture-candidate-1736.blend'))
