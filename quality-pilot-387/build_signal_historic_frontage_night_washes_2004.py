"""Illustrative source-supported facade area-light washes on existing geometry.
Light placement and intensities are only artistic appearance parameters;
not surveyed photometry or actual installation design."""
import bpy,json,math
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(scale=.8):
 D=json.load(open(R/'historic-frontage-night-wash-plan-private.json'));s=bpy.context.scene;c=bpy.data.collections.new('2004 source-supported visual frontage night washes');s.collection.children.link(c);out=[]
 for i,q in enumerate(D['proposedWashes']):
  name=f'2004 appearance-only warm frontage wash {i:03d}';d=bpy.data.lights.new(name,type='AREA');d.shape='RECTANGLE';d.size=3.0;d.size_y=1.6;d.spread=math.radians(120);d.energy=q['visualEnergy']*scale;d.color=(1.,.66,.25);o=bpy.data.objects.new(name,d);c.objects.link(o);o.location=Vector(q['point']);o.rotation_euler=(Vector(q['target'])-o.location).to_track_quat('-Z','Y').to_euler();out.append(dict(group=q['group'],supportedRays=q['supportedRays'],sourceCount=q['sourceCount']))
 assert out,'no adequately supported warm facade washes'
 return dict(lightCount=len(out),visualSupport=out,geometryChanged=False,limits=D['limits'])
