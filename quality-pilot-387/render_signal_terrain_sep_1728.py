"""Resolve physically invalid coplanar lower terrain layers without altering
path or terrain plan geometry. Actual audited zero-light pixels had exact
road/land overlap. Separate nonshared decorative surface meshes by millimetres.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-terrain-separation-render-1728';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera;obj=bpy.data.objects['1656 continuous graded mapped terrain'];m=obj.data;orig=np.array([v.co[:]for v in m.vertices]);m.calc_loop_triangles();P={i:set()for i in range(len(m.materials))}
for p in m.polygons:P[p.material_index].update(p.vertices)
assert all(not P[i].intersection(P[j]) for i in P for j in P if i!=j)
# All lower road/footway vertices are unique to their own material. Uniform
# world vertical offsets avoid seams between adjacent road polygons. No
# upper path or measured river-edge objects are changed.
d={3:.008,4:.013};rep={'limits':'Pure rendered surface separation to prevent coincident-face self-shadow. Road +8mm, footway +13mm across the mapped lower terrain overlays, uniform per layer; original RGB/roughness preserved. Underlying terrain, world physics, upper path and geographic XZ unchanged. This is millimetre-scale inferred layer separation, not a measured road height or new route.','objectsChanged':[obj.name],'layerOffsetsM':{},'actualViews':[]}
for k,z in d.items():
 iv=np.array(sorted(P[k]),np.int32);delta=obj.matrix_world.to_3x3().inverted()@Vector((0,0,z))
 for q in iv:m.vertices[int(q)].co+=delta
 rep['layerOffsetsM'][m.materials[k].name]={'worldVerticalM':z,'vertices':len(iv),'sharedOtherMaterialVertices':0}
m.update();bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();after=np.array([v.co[:]for v in m.vertices]);allother=np.array(sorted(set(range(len(m.vertices)))-P[3]-P[4]),int);assert np.array_equal(after[allother],orig[allother]);rep['untouchedVertices']=len(allother)
audit=json.load(open(J/'signal-lower-dark-audit-1725/lower-dark-audit-public.json'));checks=[]
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
for r in audit['rows']:
 p=np.array(r['firstHit']['position']);h,loc,n,i,o,T=s.ray_cast(dg,w(p+[0,.20,0]),Vector((0,0,-1)),distance=.50)
 mt=o.data.materials[o.data.polygons[i].material_index].name if h and o.type=='MESH' else None
 checks.append({'label':r['label'],'previousY':p[1],'newTopY':float(loc.z)if h else None,'deltaY':float(loc.z-p[1])if h else None,'hitObject':o.name if h else None,'material':mt})
rep['actualRayChecks']=checks
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;s.render.resolution_x=W;s.render.resolution_y=H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'terrain-separation-render-public.json').write_text(json.dumps(rep,indent=2))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};r2=rows['2248926842645933'];assert r2['role']=='appearance-reserve';q=next(z for z in json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'))['cameraDiagnostics']if z['name']=='mapped-footway');cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
for label,C,T,W,H,lens in [('lower-diagnostic',q['xyz'],[170.,-1.8,497.],800,533,30),('reserve2',r2['candidateCameraLocalM'],[153.,16.,500.],800,650,36*410/800),('upper-walk',cfg['actualWalkingHeightCameraXYZ'],[153.,7.,500.],900,600,35)]:
 look(C,T,W,H,lens);render(label+'-separated')
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-terrain-separated-1728.blend'))
