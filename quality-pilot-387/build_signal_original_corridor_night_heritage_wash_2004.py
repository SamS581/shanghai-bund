"""Re-use previously prepared source-night-supported historic façade wash
directions in the newly completed northern promenade. Bounded illustrative
area lights, not actual measured luminaire output or locations."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(scale=.60,warm=False):
 assert 0<scale<=1.
 D=json.load(open(R/'historic-frontage-night-wash-plan-private.json'))
 selected=[q for q in D['proposedWashes']if q['group']in ('177930855','177931019') and q['supportedRays']>=25]
 assert len(selected)>=4;out=[]
 for i,q in enumerate(selected):
  p=np.asarray(q['point']);t=np.asarray(q['target'],float).copy();t[2]-=2.2 if warm else 0.;assert np.linalg.norm(t-p)>4
  name=f'2004 source-informed northern heritage wash {i}'
  ld=bpy.data.lights.new(name,'AREA');ld.energy=min(2400.,max(450.,q['visualEnergy']*scale));c=np.asarray(q['sourceEncodedMedian']);c=c/max(c.max(),.01);ld.color=tuple(np.clip((.12+.88*c) if warm else (.4+.60*c),.1,1.));ld.shape='RECTANGLE';ld.size=10. if warm else 6.;ld.size_y=8. if warm else 4.;ob=bpy.data.objects.new(name,ld);bpy.context.collection.objects.link(ob);ob.location=Vector(p);ob.rotation_euler=Vector(t-p).to_track_quat('-Z','Y').to_euler();out.append(dict(supportedRays=q['supportedRays'],sourceCount=q['sourceCount'],approximateEnergy=ld.energy))
 bpy.context.view_layer.update()
 return dict(washes=len(out),sourceRaySupport=sum(q['supportedRays']for q in out),warmerSourceHue=warm,medianApproximateEnergy=float(np.median([q['approximateEnergy']for q in out])),limits='Earlier source-night facade appearance supports target directions and warm hue; area lights and output illustrative, precise fixture positions and photometry unmeasured. Current selected physical geometry unchanged.')
