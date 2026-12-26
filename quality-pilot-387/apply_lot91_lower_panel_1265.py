"""Source-informed inferred lower Lot91 material, preserving measured upper
photo atlas and original scene geometry. Dusk-only candidate."""
import bpy,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/lot91-1227';rep=json.load(open(p/'lot91-lower-palette-1265-public.json'));r=json.load(open(p/'profile-1231-public.json'));a=json.load(open(p/'atlas-1233/atlas-1233-public.json'));lo=a['profileY'][0];hi=a['profileY'][-1];band=(r['wideBandBottomY']-lo)/(hi-lo)
m=bpy.data.materials.get('1234 Lot91 construction observed upper surfaces');assert m and m.use_nodes;n=m.node_tree.nodes;l=m.node_tree.links;o=next(x for x in n if x.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket
def sc(op,a,b=0):
 t=n.new('ShaderNodeMath');t.operation=op
 for i,z in enumerate([a,b]):
  if isinstance(z,(int,float)):t.inputs[i].default_value=z
  else:l.new(z,t.inputs[i])
 return t.outputs[0]
uv=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0]);u,v=sep.outputs['X'],sep.outputs['Y']
# Narrow modeled horizontal/vertical seams on otherwise unobserved panel.
seam=sc('MAXIMUM',sc('LESS_THAN',sc('FRACT',sc('MULTIPLY',u,56.)),.055),sc('LESS_THAN',sc('FRACT',sc('MULTIPLY',v,(hi-lo)/5.5)),.065))
rgb=np.array(rep['medianSRGB']);linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
mix=n.new('ShaderNodeMixRGB');l.new(seam,mix.inputs[0]);mix.inputs[1].default_value=tuple(linear)+(1.,);mix.inputs[2].default_value=tuple(linear*.82)+(1.,)
em=n.new('ShaderNodeEmission');l.new(mix.outputs[0],em.inputs[0]);em.inputs[1].default_value=.96
gate=n.new('ShaderNodeValue');gate.outputs[0].default_value=0.;w=n.new('ShaderNodeMapRange');w.clamp=True;l.new(v,w.inputs['Value']);w.inputs['From Min'].default_value=band-.045;w.inputs['From Max'].default_value=band-.004;w.inputs['To Min'].default_value=.88;w.inputs['To Max'].default_value=0.
weight=sc('MULTIPLY',gate.outputs[0],w.outputs[0]);m0=n.new('ShaderNodeMixShader');l.new(weight,m0.inputs[0]);l.new(prior,m0.inputs[1]);l.new(em.outputs[0],m0.inputs[2]);l.new(m0.outputs[0],o.inputs['Surface'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);gate.outputs[0].default_value=float(m=='dusk' and os.getenv('BUND_LOT91_LOWER','1')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
print('1265 Lot91 lower inferred source color',rep['medianSRGB'],flush=True)
