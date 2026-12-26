"""Restore georeferenced far-bank scenery as viewed from the west shoreline.
Only uses mapped context and existing calibrated physical objects, no new
Pudong walking area or panorama billboard. Preserve compact near-field cell.
"""
import bpy,numpy as np,json,math,time
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387'; J=p/'journey-expansion-1493'; O=J/'signal-far-bank-context-actual-1667'; O.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene
base=p/'quality-pilot-959-composed-WIP.blend'
# World is Blender (x,-z,y); same anchor and units in both saved projects.
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def bounds(o):
    a=np.array([tuple(o.matrix_world@Vector(z))for z in o.bound_box])
    return a.min(0),a.max(0)
shore=['mapped far east land actual bank','actual far east retaining shoreline','actual far east bank walk strip']
key=['measured upperLandmarks','measured pearlLandmark','measured eastFacadeLandmarks','Shanghai Tower physical lower shell','SWFC physical lower shell']
with bpy.data.libraries.load(str(base),link=False)as (a,b):
    b.objects=[n for n in a.objects if n.startswith(('solid east context','Pearl support pier','Jin Mao physical stepped lower tier')) or n in shore or n in key]
objects=[o for o in b.objects if o and o.type=='MESH']
src_context=[o for o in objects if o.name.startswith('solid east context')]
# Merge prior detailed city blocks and shoreline into the existing compact scene.
# Prune compact context faces only inside those specific prior volume bounds.
city=bpy.data.objects['1651 mapped city proxy context']; old=city.data
V=np.array([v.co[:]for v in old.vertices]); F=np.array([f.vertices[:]for f in old.polygons]); M=np.array([f.material_index for f in old.polygons])
mid=V[F].mean(1); mask=np.zeros(len(F),bool)
for o in src_context:
    lo,hi=bounds(o);mask |= ((mid[:,:2]>=lo[:2]-2.0)&(mid[:,:2]<=hi[:2]+2.0)).all(1)
for o in objects:
    if o.name in key or o.name.startswith(('Pearl support pier','Jin Mao physical stepped lower tier')):
        lo,hi=bounds(o);mask |= ((mid[:,:2]>=lo[:2]-1.5)&(mid[:,:2]<=hi[:2]+1.5)).all(1)&(mid[:,2]>=lo[2]-1.0)&(mid[:,2]<=hi[2]+1)
me=bpy.data.meshes.new('1667 compact non-overlapping map context');me.from_pydata(V.tolist(),[],F[~mask].tolist());me.update()
for m in old.materials: me.materials.append(m)
me.polygons.foreach_set('material_index',M[~mask].astype('i4'));city.data=me
# Avoid far-land surface z fighting by using the old bank overlay just above
# the compact terrain. Bank elevation is only a prior estimate.
bank=bpy.data.objects.get(shore[0]); cf=bpy.data.collections.new('1667 mapped far bank scenic geometry');s.collection.children.link(cf)
for o in objects:
    cf.objects.link(o);o.hide_render=False;o.hide_set(False)
    if o.name in shore: o.location.z+=.045
# Restore physically reflective water instead of metallic dark paint.
terr=bpy.data.objects['1656 continuous graded mapped terrain'];water=next(m for m in terr.data.materials if 'Huangpu water' in m.name)
n=water.node_tree.nodes;l=water.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(.038,.057,.069,1);b.inputs['Roughness'].default_value=.20;b.inputs['Metallic'].default_value=0.;b.inputs['IOR'].default_value=1.333
g=n.new('ShaderNodeNewGeometry');no=n.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=.68;no.inputs['Detail'].default_value=3.;l.new(g.outputs['Position'],no.inputs[0]);bu=n.new('ShaderNodeBump');bu.inputs['Distance'].default_value=.15;bu.inputs['Strength'].default_value=.45;l.new(no.outputs['Fac'],bu.inputs['Height']);fine=n.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=5.8;fine.inputs['Detail'].default_value=2.;l.new(g.outputs['Position'],fine.inputs[0]);b2=n.new('ShaderNodeBump');b2.inputs['Distance'].default_value=.024;b2.inputs['Strength'].default_value=.35;l.new(fine.outputs['Fac'],b2.inputs['Height']);l.new(bu.outputs[0],b2.inputs['Normal']);l.new(b2.outputs[0],b.inputs['Normal'])
# Record projected geometric coverage by raster sampling actual evaluated scene rays.
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
cam=s.camera;c=np.array(cfg['actualWalkingHeightCameraXYZ']);target=np.array(cfg['targetXYZ'])
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.clip_end=5000
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100
s.cycles.samples=16;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.render.use_persistent_data=False
rows=[]
for label,shift in [('same-eye',np.zeros(3)),('translated-eye',np.array([-.45,0.,-4.0]))]:
    cam.location=world(c+shift);cam.rotation_euler=(world(target+shift)-cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    # sampled directions through camera frame, not a photo fit; identify first-hit surfaces
    frame=cam.data.view_frame(scene=s); frame=np.array([tuple(v)for v in frame]);xmin,xmax=frame[:,0].min(),frame[:,0].max();ymin,ymax=frame[:,1].min(),frame[:,1].max();z=frame[:,2].mean()
    counts={}
    for u in np.linspace(.035,.965,32):
      for v in np.linspace(.15,.85,20):
        direction=cam.matrix_world.to_quaternion()@Vector((xmin+u*(xmax-xmin),ymin+v*(ymax-ymin),z));direction.normalize()
        hit,loc,norm,index,obj,matrix=s.ray_cast(deps,cam.location,direction,distance=5000)
        name=obj.name if hit else 'sky';group='far bank' if name in shore else 'far-city volume' if name.startswith('solid east context') else 'landmark' if name in key or name.startswith(('Pearl support','Jin Mao physical')) else name
        counts[group]=counts.get(group,0)+1
    s.render.filepath=str(O/(label+'-dusk.png'));st=time.time();bpy.ops.render.render(write_still=True)
    rows.append({'cameraXYZ':(c+shift).tolist(),'renderSeconds':time.time()-st,'firstHitSampleCount':counts})
rep={'source':'previously calibrated/estimated mapped far bank geometry from the same coordinate frame, actual bank lines and registered landmarks; many context buildings have inferred height/profile. Not photorealistic, no panorama card or new walking zone.', 'sourceVolumes':len(src_context),'sourceVolumeFaces':sum(len(o.data.polygons)for o in src_context),'sourcePhysicalLandmarkObjects':[o.name for o in objects if o not in src_context and o.name not in shore],'shorelineObjects':shore,'removedCompactOverlaps':int(mask.sum()),'cameraTests':rows}
(O/'far-bank-context-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-far-bank-1667.blend'))
