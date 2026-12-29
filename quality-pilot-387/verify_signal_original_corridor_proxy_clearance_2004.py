"""Actual before/after scoped proxy collision audit, using identical
physical regional core and outer strip probes. Bench-blocked samples are
expected non-walkable objects, not falsely reported as open pavement."""
import bpy,numpy as np,json,runpy,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']()
D=json.load(open(R/'original-corridor-refined-deck-private.json'));E=json.load(open(R/'original-corridor-landward-extension-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);W=np.asarray(E['vertices']).reshape(-1,31,3);s=bpy.context.scene
def evaluate():
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();result={}
 for vv,which,label in ((V,'2004 original corridor refined upper promenade paving','core'),(W,'2004 original regional landward extension paving','outer')):
  counts=collections.Counter();eye=0;ground=0;checked=0
  for row in vv[::2]:
   for k in (7,12,17,22):
    p=Vector(row[k]);a=p+Vector((0,0,4));hit,l,n,ix,obj,m=s.ray_cast(deps,a,Vector((0,0,-1)),distance=8);checked+=1
    if hit and obj.name==which and abs(l.z-p.z)<.06:
     ground+=1;pos=l+Vector((0,0,1.65));eye+=int(all(not s.ray_cast(deps,pos,d,distance=.30)[0]for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0)))))
    elif hit:counts[obj.name]+=1
    else:counts['no hit']+=1
  result[label]=dict(checked=checked,exactGround=ground,eyeClear=eye,blockers=dict(counts),proxyBlocked=int(counts['1651 mapped city proxy context']),benchBlocked=int(sum(v for k,v in counts.items() if 'bench' in k)))
 return result
before=evaluate();cleanup=runpy.run_path(str(root/'build_signal_original_corridor_proxy_cleanup_2004.py'))['build']();after=evaluate();r=dict(before=before,after=after,build=cleanup,limits='Identical actual surface/eye probes; bench footprints are intentionally occupied, visitor and other obstacle collision handling remains future runtime work.')
(R/'original-corridor-proxy-clearance-evaluation-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
