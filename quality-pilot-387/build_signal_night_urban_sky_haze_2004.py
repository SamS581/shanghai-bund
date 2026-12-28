"""Replace only the existing direct visible sky with a source-constrained
smooth angular haze, retaining the existing diffuse urban bounce branch and
all geometry/lights. No backdrop photograph or claimed exact exposure."""
import bpy,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'night-urban-sky-haze-fit-private.json'));s=bpy.context.scene;nt=s.world.node_tree;N,L=nt.nodes,nt.links;p=N.get('Background');bounce=N.get('1831 inferred diffuse urban bounce')
 assert p is not None and p.type=='BACKGROUND' and bounce is not None and p!=bounce
 before=dict(diffuseStrength=float(bounce.inputs['Strength'].default_value),directStrength=float(p.inputs['Strength'].default_value),directLinks=[(x.from_node.name,x.from_socket.name)for x in p.inputs['Color'].links])
 coords=N.new('ShaderNodeTexCoord');coords.label='Physical direction for sky luminance fit';xyz=N.new('ShaderNodeSeparateXYZ');L.new(coords.outputs['Normal'],xyz.inputs[0]);a=N.new('ShaderNodeMath');a.operation='ABSOLUTE';L.new(xyz.outputs['Z'],a.inputs[0])
 ramp=N.new('ShaderNodeValToRGB');ramp.label='Source-observed nighttime angular haze';ramp.color_ramp.interpolation='LINEAR';L.new(a.outputs[0],ramp.inputs['Fac'])
 def linear(c):return c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4
 r=D['ramp'];elements=ramp.color_ramp.elements;elements[0].position=r[0]['sinElevation'];elements[0].color=(*[linear(c)for c in r[0]['encodedRGB']],1);elements[-1].position=r[-1]['sinElevation'];elements[-1].color=(*[linear(c)for c in r[-1]['encodedRGB']],1)
 for q in r[1:-1]:
  e=elements.new(q['sinElevation']);e.color=(*[linear(c)for c in q['encodedRGB']],1)
 L.new(ramp.outputs['Color'],p.inputs['Color']);p.inputs['Strength'].default_value=1.
 assert float(bounce.inputs['Strength'].default_value)==before['diffuseStrength']
 return dict(before=before,stops=len(r),limits=D['limits'])
