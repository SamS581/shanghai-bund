"""Reversible source-observed bench appearance variation. Actual timber
edge is reddish dark brown; top is reflective. Source sample colors constrain
the hypothesis but are not intrinsic reflectance measurements."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
    D=json.load(open(R/'original-corridor-next-bench-material-fit-private.json'))
    W=np.array(D['woodEdge']['medianLinearAppearance']);S=np.array(D['stone']['medianLinearAppearance'])
    results=[]
    for m in bpy.data.materials:
        if not m.use_nodes:continue
        if m.name.startswith(('2004 next corridor observed bench timber','2004 original corridor observed bench timber')):
            node=m.node_tree.nodes.get('Principled BSDF');r=next((x for x in m.node_tree.nodes if x.type=='VALTORGB'),None)
            if r is not None:
                # Top remains the same material; grazing specular reflections
                # will produce light streaks without permanently orange wood.
                r.color_ramp.elements[0].color=tuple(np.clip(W*.65,0,1))+(1,)
                r.color_ramp.elements[1].color=tuple(np.clip(W*2.7,0,1))+(1,)
            node.inputs['Roughness'].default_value=.27
            results.append(m.name)
        elif m.name.startswith(('2004 next corridor landward bench light granite','2004 original corridor landward bench light granite')):
            p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=tuple(np.clip(S*2.4,0,1))+(1,);p.inputs['Roughness'].default_value=.78;results.append(m.name)
    assert len(results)>=2
    return dict(materials=results,limits='Source appearance constrained material candidate, not an albedo estimate. Actual source comparison required.')
