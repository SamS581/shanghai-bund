"""Actual integrated near-plaza source photo silhouette candidate, with
the independently fitted young-tree crown, stem, and tripod support.
No inferred whole tree row, lower route or individual leaf survey."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_expanded_plaza_1628.py').read_text()
exec(compile(src.split('# Same source-trained camera65')[0].replace('signal-expanded-plaza-actual-1628','signal-expanded-plaza-setup-1633'),'expanded1628','exec'))
J=p/'journey-expansion-1493';D7=J/'signal-tree-crown-candidate';O=J/'signal-tree-crown-actual-1633';O.mkdir(exist_ok=True)
tree,ntree=load_fixture(D7,'young-tree-crown-geometry-v1','1633 source-shell young tree crown');trunk,ntr=load_fixture(D4,'tree-support-geometry-v1','1633 source tripod and trunk')
for mat in tree.data.materials:
 mat.use_backface_culling=False
crown=json.load(open(D7/'young-tree-crown-geometry-v1-public.json'));pit=np.array(crown['pitCenterXYZ']);c=np.array(grade['gradePlaneCenterXYZ']);co=np.array(grade['gradePlaneXZSlopeIntercept']);targetY=co[0]*(pit[0]-c[0])+co[1]*(pit[2]-c[2])+co[2];delta=float(targetY-pit[1]);added_pit=0
# Pit is source-fitted horizontal with small difference from local
# candidate grade; follow the inferred sloped substrate, not floating.
if abs(delta)<.12:
 ob,n=load_fixture(D4,'tree-pit-decal-geometry-v1','1633 measured pit outline on candidate grade')
 for vt in ob.data.vertices:
  x,z=float(vt.co.x),float(-vt.co.y);vt.co.z=co[0]*(x-c[0])+co[1]*(z-c[2])+co[2]+.003
 ob.data.update();added_pit=n
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
# Same source-trained crop as initial diagnostic, and actual physical
# walking-height viewpoint is intentionally not certified lower access.
cams=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];C3=cams[65];tar=np.array([191.,-5.5,546.8]);fw=tar-C3;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C3);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*850/1080;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.resolution_x=810;s.render.resolution_y=540;s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075
r={'crownTriangles':ntree,'trunkTriangles':ntr,'pitTriangles':added_pit,'pitFittedVsCandidateGradeOffsetM':delta,'cameraWorld':C3.tolist(),'crownValidation':'Six training silhouette/color views; actual geometry remains source-informed physical proxy, not precise surveyed leaves or selected scene. Source camera not ground-level navigation. No unrelated tree row or lower access claims.'};(O/'tree-integration-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
s.render.filepath=str(O/'source65-tree.png');t=time.time();bpy.ops.render.render(write_still=True);r['actualRender']=True;r['seconds']=time.time()-t;(O/'tree-integration-public.json').write_text(json.dumps(r,indent=2))
