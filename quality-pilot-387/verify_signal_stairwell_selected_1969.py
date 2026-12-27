"""Reopen selected packed dusk file and replicate identical held-out crop.
Also export current Shanghai Tower candidate object extents for the next
geometry-only silhouette trial."""
import bpy,json,numpy as np,hashlib,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';E=J/'signal-east-multiview-1958';s=bpy.context.scene
def meshhash(ob):
 P=np.array([ob.matrix_world@v.co for v in ob.data.vertices],dtype=np.float32)
 I=np.array([l.vertex_index for l in ob.data.loops],dtype=np.int32)
 return hashlib.sha256(P.tobytes()+I.tobytes()).hexdigest()
o=bpy.data.objects['1742 source-constrained long recessed stair and guard']
rep={'stairwellTopologySHA256':meshhash(o),'stairwellVertices':len(o.data.vertices),'stairwellPolygons':len(o.data.polygons),'cameraLocation':list(s.camera.location),'cameraRotation':list(s.camera.rotation_euler),'cameraLens':s.camera.data.lens,'newFixtureObjects':len([o for o in bpy.data.objects if o.name.startswith('1968 stairwell')]),'selectedPhotoImages':[{'name':i.name,'packed':bool(i.packed_file)} for i in bpy.data.images if 'stairwall' in i.name]}
variant=sys.argv[-1];assert variant in ['baseline','selected']
(O/f'stairwall-{variant}-mesh-audit-public.json').write_text(json.dumps(rep,indent=2))
if variant=='baseline':raise SystemExit
assert all(i['packed'] for i in rep['selectedPhotoImages'])
# Audit currently selected formal tower mesh around the design location; large
# general city or photograph-projection helper meshes are kept separate.
out=[]
for ob in s.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 if not any(x in ob.name.lower() for x in ('tower','east','landmark','shanghai','pudong','context')):continue
 q=np.array([ob.matrix_world@Vector(v) for v in ob.bound_box]);p=q[:,[0,2,1]];p[:,2]*=-1
 lo,hi=p.min(0),p.max(0);mid=(lo+hi)/2
 if np.linalg.norm(mid[[0,2]]-[1471,475])<120 and hi[1]-lo[1]>170:
  out.append({'name':ob.name,'boundsMap':[lo.tolist(),hi.tolist()],'materials':[q.name if q else None for q in ob.data.materials],'vertices':len(ob.data.vertices)})
(E/'east-current-shanghai-tower-mesh-audit-public.json').write_text(json.dumps(out,indent=2));print('TOWER MESHES',out,flush=True)
frames=json.load(open(O/'wall-reserve-camera-frames-private.json'));q=frames['66'];plan=json.load(open(O/'stairwall-stone-render-public.json'));crop=next(v['crop']for v in plan['views']if v['row']==66 and v['variant']=='stone-fixtures');x,y,X,Y=crop
def w(p):return Vector((p[0],-p[2],p[1]))
cam=s.camera;cam.location=w(q['C']);cam.rotation_euler=(w(q['target'])-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*q['F']/q['W']
s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];s.render.resolution_percentage=50;s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
bpy.context.view_layer.update();s.render.filepath=str(O/'stairwall-selected-reserve66-reopened-private.png');bpy.ops.render.render(write_still=True)
