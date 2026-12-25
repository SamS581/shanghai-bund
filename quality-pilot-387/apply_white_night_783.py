"""Actual 2024 nighttime image mapped to measured solid white facade;
independent mode preserves observed dusk and daytime.
Source texture CC BY-SA 4.0 Lloyd Tudor; native resolution is limited."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/night-west-783';rows=[]
for name in ['714 front limestone','714 front limestone pilaster','714 front dark glazing','714 tall lobby glazing']:
 ma=bpy.data.materials.get(name)
 if not ma:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=n.get('Material Output');source=next(q for q in n if q.type=='TEX_IMAGE' and '710' in q.image.name);prev=out.inputs['Surface'].links[0].from_socket
 im=n.new('ShaderNodeTexImage');im.name='783 original nighttime rectified';im.image=bpy.data.images.load(str(p/'actual-white-night-783-rgba.png'),check_existing=True);im.image.pack();im.extension='CLIP';l.new(source.inputs['Vector'].links[0].from_socket,im.inputs['Vector'])
 em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);em.inputs['Strength'].default_value=1.0
 t=n.new('ShaderNodeValue');t.name='783 observed night only';t.outputs[0].default_value=0.
 q=n.new('ShaderNodeMath');q.operation='MULTIPLY';l.new(t.outputs[0],q.inputs[0]);l.new(im.outputs['Alpha'],q.inputs[1]);mix=n.new('ShaderNodeMixShader');l.new(q.outputs[0],mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);rows.append(name)
rep={'materials':rows,'source':'Lloyd Tudor, The Bund, Shanghai at night.jpg, CC BY-SA 4.0','mode':'night only','actualRadianceWeight':.86,'limits':'Radiance blend on source-supported static surfaces only. Historical photo exposure and current condition unverified; physical inferred nighttime remains where unobserved.'};(p/'apply-783-public.json').write_text(json.dumps(rep,indent=2));print('783',rep,flush=True)
