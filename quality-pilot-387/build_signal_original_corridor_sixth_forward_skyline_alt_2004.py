"""Use the validated dusk forward source-depth grid as approximate alternate
lighting geometry. No claim measured daylight/night source radiance.
Day neutral physically shaded detail; night dusk-informed bounded emission."""
import bpy,runpy
from pathlib import Path
root=Path.cwd()/'quality-pilot-387'
def build(mode):
 assert mode in ('day','night')
 v=runpy.run_path(str(root/'build_signal_original_corridor_sixth_forward_skyline_anchor_2004.py'))['build'](0.)
 m=bpy.data.materials['2004 bounded forward source supported dusk surface'];N,L=m.node_tree.nodes,m.node_tree.links;E=next(n for n in N if n.type=='EMISSION');M=next(n for n in N if n.type=='MIX_SHADER');original=E.inputs['Color'].links[0].from_socket
 if mode=='day':
  g=N.new('ShaderNodeRGBToBW');L.new(original,g.inputs[0]);rg=N.new('ShaderNodeMapRange');rg.clamp=True;rg.inputs['From Min'].default_value=.015;rg.inputs['From Max'].default_value=.75;rg.inputs['To Min'].default_value=.12;rg.inputs['To Max'].default_value=.55;L.new(g.outputs[0],rg.inputs['Value'])
  tone=N.new('ShaderNodeMixRGB');tone.blend_type='MULTIPLY';tone.inputs[0].default_value=1.;tone.inputs[1].default_value=(.85,.92,1.,1.);L.new(rg.outputs[0],tone.inputs[2])
  P=N.new('ShaderNodeBsdfPrincipled');P.inputs['Roughness'].default_value=.70;P.inputs['Metallic'].default_value=.08;L.new(tone.outputs[0],P.inputs['Base Color']);L.new(P.outputs[0],M.inputs[2]);N.remove(E)
 else:E.inputs['Strength'].default_value=.36
 return dict(**v,alternateMode=mode,appearanceLimits='Dusk-informed source geometry and texture only, day neutral approximate albedo or bounded dim night color. No measured alternate lighting claim.')
