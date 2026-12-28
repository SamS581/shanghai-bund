"""Verify actual evaluated meshes at sampled times and interpolation midpoints."""
from pathlib import Path
import bpy,numpy as np,runpy,json
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors';root=Path.cwd()/'quality-pilot-387';o,V,plan=runpy.run_path(str(root/'build_signal_real_mocap_walk_lane_2004.py'))['build']();s=bpy.context.scene
def eval_at(pose):
 frame=1+pose*24/20;s.frame_set(int(frame),subframe=frame-int(frame));bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();ev=o.evaluated_get(dep);m=ev.to_mesh();a=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',a);ev.to_mesh_clear();return a.reshape(-1,3)
e=[]
for pose in range(len(V)):e.append(float(np.abs(eval_at(pose)-V[pose]).max()))
mid=[]
for pose in range(len(V)-1):mid.append(float(np.abs(eval_at(pose+.5)-(V[pose]+V[pose+1])*.5).max()))
out=dict(poses=len(V),interpolationMidpoints=len(mid),maxPoseErrorM=max(e),maxMidpointErrorM=max(mid),limits='Exact evaluated pose and linear interpolation checks, not a proof of natural gait or loop.')
assert out['maxPoseErrorM']<.002 and out['maxMidpointErrorM']<.002,out
(R/'mocap-walk-evaluated-audit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
