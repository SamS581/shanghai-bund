"""Reproject independently calibrated night appearance onto the two selected
physical hotel masses, preserving exact geometry and all other lighting.
The input texture is bounded to visible training-photograph support."""
import bpy,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(strength=.95,taper=False):
    audit=json.load(open(R/('hyatt-night-taper-appearance-private.json' if taper else 'hyatt-night-facade-appearance-private.json')));out=[]
    for q in audit:
        k=q['tower'];matches=[o for o in bpy.context.scene.objects if o.name.startswith('2004 northern Hyatt on Bund twin ') and o.name.endswith(f' upper {k}') and not o.hide_render]
        assert len(matches)==1, matches
        o=matches[0];assert o.data.uv_layers.get('physical footprint facade UV')
        old=o.data.materials[0];m=old.copy();m.name=old.name+' observed night'
        o.data.materials[0]=m;nt=m.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF')
        im=bpy.data.images.load(str(R/(q['taperFile'] if taper else q['file'])),check_existing=True);im.pack()
        t=N.new('ShaderNodeTexImage');t.image=im;t.interpolation='Linear';t.extension='EXTEND'
        u=N.new('ShaderNodeUVMap');u.uv_map='physical footprint facade UV';L.new(u.outputs['UV'],t.inputs['Vector']);L.new(t.outputs['Color'],p.inputs['Base Color']);L.new(t.outputs['Color'],p.inputs['Emission Color'])
        p.inputs['Emission Strength'].default_value=strength
        out.append(dict(tower=k,faces=len(o.data.polygons),sourceSupportedTexels=q['supportedTexels'],emissionStrength=strength,inferredTaperTexels=q.get('inferredTaperTexels',0) if taper else 0,limits='Source color not measured radiance; unseen and lower surface inferred dark.'))
    return out
