"""For first-region dusk evaluation only, temporarily disable the two scenic
optical light bands fitted to sixth-region source photos. Keep the existing
physical nonperiodic water BSDF and actual water mesh. No global selection;
actual source views required to judge the local comparison.
"""
import bpy

def build():
 m=bpy.data.materials.get('2004 original corridor nonperiodic dusk river trial');assert m and m.use_nodes;N,L=m.node_tree.nodes,m.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_MATERIAL'and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket;P=next(n for n in N if n.type=='BSDF_PRINCIPLED');assert prior.node.type=='MIX_SHADER';L.new(P.outputs[0],out.inputs['Surface']);return dict(removedLocalOpticalOverlay=True,physicalWaterBSDFRetained=True,limits='Temporarily remove sixth-only camera reflection band overlay for first-region dusk comparison. Water geometry and physical nonperiodic surface untouched. Source river color and ripple accuracy remain to be tested.')
