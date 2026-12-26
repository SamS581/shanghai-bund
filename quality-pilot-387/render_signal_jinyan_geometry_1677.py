"""Apply validated roof-corner geometry correction only to Jin Yan building
1156865542 within the existing coherent physical facade mesh. The base is
unchanged, source-fit translation applied to every one of its vertices;
vertical scale corrects previously overestimated cornice elevation.
No source photo composited, no change to other building groups."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-jinyan-roof-correspondence-1677';s=bpy.context.scene
r=json.load(open(O/'jinyan-roof-correspondence-public.json'));ob=bpy.data.objects['1665 physical coherent near-context facade bodies'];me=ob.data;face_start=6574;face_count=11319;F=np.array([tuple(q.vertices)for q in me.polygons]);ids=np.unique(F[face_start:face_start+face_count].ravel());other=np.unique(np.r_[F[:face_start].ravel(),F[face_start+face_count:].ravel()]);assert np.intersect1d(ids,other).size==0
base=r['fixedBaseY'];height=r['newCorniceY'];old=r['oldCorniceY'];scale=(height-base)/(old-base);dx,dz=r['rigidHorizontalShiftXZ'];matrix=ob.matrix_world;inv=matrix.inverted()
for i in ids:
 v=matrix@me.vertices[i].co;v.x+=dx;v.y-=dz;v.z=base+(v.z-base)*scale;me.vertices[i].co=inv@v
me.update()
r.update({'actualModifiedVertices':len(ids),'actualModifiedTriangles':face_count,'unchangedOtherTriangles':len(me.polygons)-face_count,'heightScale':scale,'geometryMaterialSource':'CP813 physical authored stone/window mesh with observed corner correction', 'views':[]})
# Actual same camera and translated scenes, identical canopy and city prior.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.]);cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for label,c in [('source65',C[65]),('source62',C[62]),('source70',C[70]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-corrected-roof.png'));st=time.time();bpy.ops.render.render(write_still=True)
 r['views'].append({'view':label,'seconds':time.time()-st});(O/'jinyan-geometry-render-public.json').write_text(json.dumps(r,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-jinyan-cornice-1677.blend'))
