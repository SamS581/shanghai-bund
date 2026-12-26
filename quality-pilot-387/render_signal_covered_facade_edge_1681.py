"""Apply held-out vertical edge horizontal correction and provisional top
height to only construction-covered building 1156865544. Preserve native
architecture projection; replace all three depth maps with recomputed
model depth of same modified actual geometry. No source image backdrop."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-covered-facade-edge-1681';s=bpy.context.scene
r=json.load(open(O/'covered-facade-edge-public.json'));ob=bpy.data.objects['1665 physical coherent near-context facade bodies'];me=ob.data;F=np.array([tuple(q.vertices)for q in me.polygons]);ids=np.unique(F[17893:23302].ravel());other=np.unique(F[:17893].ravel());assert np.intersect1d(ids,other).size==0
base=r['fixedBaseY'];scale=(r['estimatedTopY']-base)/(r['oldTopY']-base);dx,dz=r['rigidHorizontalShiftXZ'];matrix=ob.matrix_world;inv=matrix.inverted()
for i in ids:
 v=matrix@me.vertices[i].co;v.x+=dx;v.y-=dz;v.z=base+(v.z-base)*scale;me.vertices[i].co=inv@v
me.update();changed=0
for i in(60,65,73):
 g=bpy.data.node_groups[f'1678 west source{i} depth-gated verified architecture'];node=next(q for q in g.nodes if q.bl_idname=='ShaderNodeTexImage'and 'axial model depth'in q.name);node.image=bpy.data.images.load(str(O/f'source{i}-revised-west-depth-private.png'),check_existing=True);node.image.colorspace_settings.name='Non-Color';changed+=1
r.update({'modifiedGeometryVertices':len(ids),'modifiedTriangles':5409,'otherFacadeTrianglesUnchanged':17893,'verticalScale':scale,'projectiveDepthMapsReplaced':changed,'views':[]})
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.]);cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for label,c in [('source70',C[70]),('source65',C[65]),('source62',C[62]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-covered-edge.png'));st=time.time();bpy.ops.render.render(write_still=True);r['views'].append({'view':label,'seconds':time.time()-st});(O/'covered-facade-render-public.json').write_text(json.dumps(r,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-west-covered-edge-1681.blend'))
