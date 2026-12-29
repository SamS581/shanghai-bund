"""Selected local dusk scenic depth-grid and source-validated visibility
correction of a single wrong legacy projection. Prior physical towers and
selected base files unchanged, no complete surveyed city claim."""
import bpy,numpy as np,json,runpy
from pathlib import Path
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-sixth-pudong-track-visible-depth-audit-private.json'));name='1965 selected green upper landmark physical planes';ev=[q for q in D if q.get('object')==name];z=np.asarray([q['rangeDeltaM']for q in ev]);assert len(ev)>=12 and len({q['row']for q in ev})>=2 and np.median(z)<-300 and (z<-30).sum()>=10
 ob=bpy.data.objects[name];assert ob.type=='MESH';ob.hide_render=True
 v=runpy.run_path(str(root/'build_signal_original_corridor_sixth_pudong_skyline_anchor_2004.py'))['build'](0.)
 return dict(anchor=v,legacyProjectionHidden=True,trainingDepthRays=len(ev),medianNearDepthM=float(np.median(z)),limits='Local dusk only. Two independent whole-photo tests validated regional appearance, not surveyed city geometry; genuine physical tower meshes remain.')
