"""Evaluate source-retargeted exact shape poses and the closed scene seam."""
from pathlib import Path
import bpy,numpy as np,json,runpy
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors';root=Path.cwd()/'quality-pilot-387';o,V,plan=runpy.run_path(str(root/'build_signal_real_mocap_closed_walk_2004.py'))['build']();s=bpy.context.scene
def sample(pose):
 frame=1+pose*337/(len(V)-1);s.frame_set(int(frame),subframe=frame-int(frame));bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dep);m=ev.to_mesh();a=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',a);ev.to_mesh_clear();return a.reshape(-1,3)
e=[]
for pose in range(len(V)):e.append(float(np.abs(sample(pose)-V[pose]).max()))
mid=[]
for pose in range(len(V)-1):mid.append(float(np.abs(sample(pose+.5)-(V[pose]+V[pose+1])*.5).max()))
close=float(np.abs(sample(len(V)-1)-sample(0)).max())
out=dict(poses=len(V),interpolationMidpoints=len(mid),maxPoseErrorM=max(e),maxMidpointErrorM=max(mid),exactRenderedGeometrySeamM=close,limits='Actual evaluated mesh test, not yet a claim of natural crowd behavior.')
assert out['maxPoseErrorM']<.002 and out['maxMidpointErrorM']<.002 and close<.0001,out
(R/'mocap-closed-walk-evaluated-audit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
