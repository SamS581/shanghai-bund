"""Select separately bounded lower mature canopy inferred from 3+ source
vegetation masks within 1.4m horizontally and 4.2m below a stereo-supported
crown voxel. Original measured-bounded crown and trunks remain unchanged."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-mature-lower-canopies-1676';O.mkdir(exist_ok=True);S=J/'signal-mature-roadside-canopies-1675'
# Reuse deterministic physical leaf construction from checkpoint821; this
# is a separate material/mesh, no changes to measured constrained geometry.
q=(p/'render_signal_mature_roadside_canopies_1675.py').read_text().split('# Separately infer approximate supporting trunks')[0]
q=q.replace("mature-crown-stereo-constrained-private.npz","mature-crown-bounded-lower-candidate-private.npz").replace(";dist=d['measurementDistanceM']","").replace("signal-mature-roadside-canopies-1675","signal-mature-roadside-canopies-1675").replace("1675", "1676")
# Restore only file and folder references changed by label substitution.
q=q.replace("signal-mature-roadside-canopies-1676","signal-mature-roadside-canopies-1675").replace("1676 observed mature roadside canopy hull foliage","1676 inferred bounded lower mature canopy")
ns={'__name__':'__main__'};exec(compile(q,'lower canopy physical setup','exec'),ns);ob=ns['ob'];s=bpy.context.scene;cam=s.camera
report=json.load(open(S/'mature-crown-bounded-lower-candidate-public.json'));report.update({'newLowerLeafCount':len(ns['V0'])*16,'newLowerTriangles':len(ns['faces']),'priorStereoConstrainedObjectUnchanged':True})
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.])
def world(v):return Vector([float(v[0]),-float(v[2]),float(v[1])])
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
rows=[]
for lab,c in [('source65',C[65]),('source70',C[70]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(lab+'-lower.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':lab,'seconds':time.time()-st});report['views']=rows;(O/'lower-canopy-render-public.json').write_text(json.dumps(report,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-mature-lower-1676.blend'))
