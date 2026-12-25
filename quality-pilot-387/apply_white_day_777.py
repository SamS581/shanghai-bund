"""Daytime-only PBR inferred native detail on 714 facade. Dusk actual
radiance and physical night preserved exactly. No new daytime source photo."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/white-facade-front-707';rows=[]
for name in ['714 front limestone','714 front limestone pilaster','714 front dark glazing','714 tall lobby glazing']:
 ma=bpy.data.materials.get(name)
 if not ma:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');source=next(q for q in n if q.type=='TEX_IMAGE' and '710' in q.image.name);glass='glazing' in name;im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(p/('inferred-day-glass-777-rgba.png' if glass else 'inferred-day-stone-777-rgba.png')),check_existing=True);im.image.pack();im.extension='CLIP';l.new(source.inputs['Vector'].links[0].from_socket,im.inputs['Vector']);t=n.new('ShaderNodeValue');t.name='777 inferred day facade albedo';t.outputs[0].default_value=0.;inner=n.new('ShaderNodeMixRGB');inner.inputs[1].default_value=(.11,.13,.15,1) if glass else (.47,.465,.45,1);l.new(im.outputs['Alpha'],inner.inputs[0]);l.new(im.outputs['Color'],inner.inputs[2]);m=n.new('ShaderNodeMixRGB');m.inputs[1].default_value=bs.inputs['Base Color'].default_value;l.new(t.outputs[0],m.inputs[0]);l.new(inner.outputs[0],m.inputs[2]);l.new(m.outputs[0],bs.inputs['Base Color']);rows.append(name)
 if glass:
  r=n.new('ShaderNodeMapRange');r.inputs['From Min'].default_value=0.;r.inputs['From Max'].default_value=1.;r.inputs['To Min'].default_value=bs.inputs['Roughness'].default_value;r.inputs['To Max'].default_value=.23;l.new(t.outputs[0],r.inputs['Value']);l.new(r.outputs[0],bs.inputs['Roughness'])
print('777 inferred daytime surface detail',rows,flush=True)
