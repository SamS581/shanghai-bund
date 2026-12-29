"""Local nighttime context fill for additional source-supported historic
facade groups. Measured appearance directions and hues, inferred area light
outputs; no survey of actual emitters. Existing selected groups unchanged.
"""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'historic-frontage-night-wash-plan-private.json'));G=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));P=np.asarray(G['vertices']).reshape(-1,31,3)[140,15];groups={};out=[]
 for q in D['proposedWashes']:
  if q['group'] in ('177930855','177931019'):continue
  dist=float(np.linalg.norm((np.asarray(q['target'])-P)[:2]));
  if q['supportedRays']<25 or dist>145:continue
  groups.setdefault(q['group'],[]).append(q)
 for group,rows in groups.items():
  for i,q in enumerate(rows):
   p=np.asarray(q['point']);t=np.asarray(q['target'],float).copy();t[2]-=2.2;assert np.linalg.norm(t-p)>4
   name=f'2004 source-informed continuous heritage wash {group} {i}';ld=bpy.data.lights.new(name,'AREA');ld.energy=min(1500.,max(300.,q['visualEnergy']*.24));rgb=np.asarray(q['sourceEncodedMedian']);rgb/=max(rgb.max(),.01);ld.color=tuple(np.clip(.17+.83*rgb,.1,1.));ld.shape='RECTANGLE';ld.size=12.;ld.size_y=8.;ob=bpy.data.objects.new(name,ld);bpy.context.collection.objects.link(ob);ob.location=Vector(p);ob.rotation_euler=Vector(t-p).to_track_quat('-Z','Y').to_euler();out.append(dict(group=group,supportedRays=q['supportedRays'],sourceCount=q['sourceCount'],approximateEnergy=ld.energy))
 bpy.context.view_layer.update();return dict(additionalGroups=len(groups),additionalWashAreas=len(out),sourceRaySupport=sum(q['supportedRays']for q in out),medianApproximateEnergy=float(np.median([q['approximateEnergy']for q in out]))if out else 0.,limits='Source-night target and hue on real heritage geometry; softer additional inferred washes, illumination hypothesis only. No absolute radiometry or fixture survey; compare actual same-eye render.')
