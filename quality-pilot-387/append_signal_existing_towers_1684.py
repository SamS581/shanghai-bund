"""Reuse existing measured landmark models for Bund Center, Union tower and
Waldorf as distant west-bank context. No new active route. Preserve compact
geometry and compare actual preview renders before selecting.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-existing-towers-1684';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;source=J.parent/'quality-pilot-959-composed-WIP.blend'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.])
# Inspect only overlapping near/short proxies. Never remove entire combined
# map context or nearby authentic architecture.
boxes=[(-338,-254,530,616),(-90,-47,497,541),(-89,-52,435,482)]
existing=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 b=np.array([list(o.matrix_world@Vector(co)) for co in o.bound_box]);b=b[:,[0,2,1]];b[:,2]*=-1
 if not(-360<b[:,0].mean()<0 and b[:,1].max()>15 and 400<b[:,2].mean()<650):continue
 for lo,hi,zlo,zhi in boxes:
  if lo-7<b[:,0].mean()<hi+7 and zlo-7<b[:,2].mean()<zhi+7:
   existing.append({'name':o.name,'min':b.min(0).tolist(),'max':b.max(0).tolist(),'poly':len(o.data.polygons),'materials':[m.name for m in o.data.materials if m]})
   break
with bpy.data.libraries.load(str(source),link=False) as (src,dst):
 dst.objects=[n for n in src.objects if n.startswith(('873 ','921 '))]
loaded=[]
for ob in dst.objects:
 if ob is None or ob.type!='MESH':continue
 s.collection.objects.link(ob);ob.hide_render=False;ob.hide_viewport=False;loaded.append(ob)
# Old landmark texture paths not present in restored archive. Explicitly
# disable only their missing photo layers with packed transparent RGBA,
# retaining the actual physical facade materials. Never introduce a pink
# missing texture or silently claim those source layers are recovered.
missing=[]
for im in list(bpy.data.images):
 if im.source!='FILE' or im.packed_file or not im.filepath:continue
 path=Path(bpy.path.abspath(im.filepath))
 if path.exists():continue
 if not any(k in str(path) for k in ['bund-center-871','south-context-tower-914']):continue
 name=im.name;missing.append(name);replacement=bpy.data.images.new('transparent missing historical source '+name,width=1,height=1,alpha=True);replacement.pixels[:]=[0.,0.,0.,0.];replacement.pack();im.user_remap(replacement);bpy.data.images.remove(im)
report={'unavailableOldPhotoLayersDisabled':missing,'appendedLandmarkObjects':len(loaded),'appendedPolygons':sum(len(o.data.polygons) for o in loaded),'existingOverlappingCandidateObjects':existing,'limits':'Reuses previous photograph-informed physical landmark geometry, not exact building surveys. No newly inferred walking area. Actual preview and heldout testing required.','views':[]}
(O/'existing-towers-public.json').write_text(json.dumps(report,indent=2))
def w(v):return Vector((v[0],-v[2],v[1]))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=6;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for lab,c in []:
 cam.location=w(c);cam.rotation_euler=(w(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(lab+'.png'));st=time.time();bpy.ops.render.render(write_still=True);report['views'].append({'view':lab,'seconds':time.time()-st})
(O/'existing-towers-public.json').write_text(json.dumps(report,indent=2));s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-existing-towers-1684.blend'))
