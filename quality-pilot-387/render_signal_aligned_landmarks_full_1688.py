"""Quality gate at the native 900x600 benchmark resolution for selected
batched canopy + existing landmark candidate. No new changes to geometry.
"""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-aligned-landmarks-1688';s=bpy.context.scene;cam=s.camera
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.])
def w(v):return Vector((v[0],-v[2],v[1]))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
r=json.load(open(O/'landmark-texture-render-public.json'));r.setdefault('fullQualityViews',[])
for lab,c in [('source65-full',C[65]),('source70-full',C[70]),('source62-full',C[62]),('walk-full',c0),('walk-translated-full',c0+np.array([-0.45,0,-4.]))]:
 if (O/(lab+'.png')).exists():continue
 cam.location=w(c);cam.rotation_euler=(w(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(lab+'.png'));st=time.time();bpy.ops.render.render(write_still=True);r['fullQualityViews'].append({'label':lab,'seconds':time.time()-st});(O/'landmark-texture-render-public.json').write_text(json.dumps(r,indent=2))
