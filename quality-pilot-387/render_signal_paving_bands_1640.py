"""CPU-safe actual 1637 preview for the same source camera. Conservative
camera-frustum LOD omits meshes entirely outside an expanded direct-view
cone; only in the ephemeral candidate scene, never the saved shared scene.
Indirect reflections/shadows may differ; do not treat it as a matched
photometric benchmark."""
import bpy,numpy as np,json,math,time,sys,gc
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_paving_bands_1637.py').read_text();exec(compile(src.split('for k in keys:')[0].replace("O=J/'signal-plaza-paving-bands-actual-1637'","O=J/'signal-plaza-paving-bands-setup-1640'"),'plaza_1637','exec'))
O=J/'signal-plaza-paving-bands-actual-1640';O.mkdir(exist_ok=True);key='source65-plaza';idx,tar,ff=cases[key];c=cams[idx];fw=tar-c;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*ff/1080;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;bpy.context.view_layer.update();iv=cam.matrix_world.inverted();hf=math.atan(18/cam.data.lens)+math.radians(23.);vf=math.atan(12/cam.data.lens)+math.radians(23.);tx,ty=math.tan(hf),math.tan(vf)
removed=[];already=[];parent_names={o.parent.name for o in s.objects if o.parent is not None};print('1640 planning direct frustum for',len(s.objects),'objects',flush=True)
# Check original bounding corners against every expanded view plane. All
# corners outside the same plane implies the entire convex bbox lies outside.
# Do not remove lights, cameras, collection instances, large global terrain
# objects straddling the view, or candidate fixtures in the direct view.
for ob in list(s.objects):
 if ob.type!='MESH' or ob==cam or ob.name in parent_names or len(ob.constraints) or len(ob.modifiers):continue
 if ob.hide_render:
  already.append(ob.name);continue
 bc=np.array([tuple(iv@(ob.matrix_world@Vector(x)))for x in ob.bound_box]);z=-bc[:,2];out=[np.all(z<-.5),np.all(bc[:,0]>z*tx+.5),np.all(bc[:,0]<-z*tx-.5),np.all(bc[:,1]>z*ty+.5),np.all(bc[:,1]<-z*ty-.5)]
 # Close objects within 8m retained for plausible indirect appearance.
 mn=bc.min(0);mx=bc.max(0);nearest=np.maximum(np.maximum(mn,-mx),0.);dist=float(np.linalg.norm(nearest))
 if any(out) and dist>8.:removed.append(ob.name)
print('1640 batch removing',len(removed),len(already),flush=True)
obs=[bpy.data.objects.get(n)for n in removed+already];bpy.data.batch_remove(ids=[o for o in obs if o is not None]);print('1640 objects removed',flush=True)
meshes=[m for m in bpy.data.meshes if m.users==0];bpy.data.batch_remove(ids=meshes)
mats=[m for m in bpy.data.materials if m.users==0];bpy.data.batch_remove(ids=mats)
ims=[im for im in bpy.data.images if im.users==0 and im.type!='RENDER_RESULT'];bpy.data.batch_remove(ids=ims)
gc.collect();bpy.context.view_layer.update();rep={'actualAudit1637':r,'camera':c.tolist(),'cameraExpandedFOVHalfAnglesDeg':[math.degrees(hf),math.degrees(vf)],'previouslyHiddenMeshesFreed':already,'outOfExpandedFrustumMeshesOmitted':removed,'limits':'Only ephemeral candidate visualization. Direct-view bbox test with 23 degree margin; indirect reflections/occlusion/color can change, no same-scene photometric comparison or route certification.'};(O/'bounded-frustum-audit-public.json').write_text(json.dumps(rep,indent=2));print('1640 freed',len(already),len(removed),flush=True)
s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.samples=16;s.cycles.adaptive_threshold=.08;s.cycles.use_denoising=False;s.render.filepath=str(O/'source65-plaza.png');t=time.time();bpy.ops.render.render(write_still=True);rep['actualRender']=True;rep['seconds']=time.time()-t;(O/'bounded-frustum-audit-public.json').write_text(json.dumps(rep,indent=2))
