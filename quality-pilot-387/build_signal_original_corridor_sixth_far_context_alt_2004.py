"""Re-use source-constrained far-bank scenery depth in day/night modes.
Dusk color only informs an explicitly approximate neutral daytime material
or dim night appearance; do not reuse dusk sky, water reflections or claim
independently captured day/night radiance."""
import bpy,runpy
from pathlib import Path
root=Path.cwd()/'quality-pilot-387'
def build(mode):
 assert mode in ('day','night')
 result=runpy.run_path(str(root/'build_signal_original_corridor_sixth_far_skyline_2004.py'))['build'](False,True)
 m=bpy.data.materials['2004 sixth far skyline observed color and alpha'];N,L=m.node_tree.nodes,m.node_tree.links;E=next(n for n in N if n.type=='EMISSION');M=next(n for n in N if n.type=='MIX_SHADER');original=E.inputs['Color'].links[0].from_socket
 if mode=='day':
  # Approximate daytime stone/glass reflectance, keep source silhouette and
  # relative facade texture. Remove emissive source dusk color cast.
  g=N.new('ShaderNodeRGBToBW');L.new(original,g.inputs[0]);rg=N.new('ShaderNodeMapRange');rg.clamp=True;rg.inputs['From Min'].default_value=.015;rg.inputs['From Max'].default_value=.75;rg.inputs['To Min'].default_value=.13;rg.inputs['To Max'].default_value=.55;L.new(g.outputs[0],rg.inputs['Value'])
  tone=N.new('ShaderNodeMixRGB');tone.blend_type='MULTIPLY';tone.inputs[0].default_value=1.;tone.inputs[1].default_value=(.82,.91,1.,1.);L.new(rg.outputs[0],tone.inputs[2])
  P=N.new('ShaderNodeBsdfPrincipled');P.inputs['Roughness'].default_value=.72;P.inputs['Metallic'].default_value=.08;L.new(tone.outputs[0],P.inputs['Base Color']);L.new(P.outputs[0],M.inputs[2]);N.remove(E)
 else:
  # Source dusk luminance detail, dimmed as approximation. Preserve night
  # world and independent landmark lighting; not source night photography.
  E.inputs['Strength'].default_value=.32
 return dict(**result,alternateMode=mode,limits='Source-constrained depth/scenery silhouette retained. Day neutral physical shader or bounded dusk-informed night color are explicit approximate appearance, not measured day/night radiance. No corrected dusk sky or reflection used.')
