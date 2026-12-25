"""Actual observed night colors on measured east/south tower faces, inferred
photographically calibrated warm illumination on other faces/cornices. The
image is fixed to physical UVs, never a camera-facing card. Reversible modes."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'customs-tower-native-614';R=json.load(open(d/'night-tower-659-private.json'))
def srgb(x):return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
def scalar(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(float,int)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def layer(ma,key=None,oldUpper=False,stone=None):
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket;bs=n.get('Principled BSDF');sw=n.new('ShaderNodeValue');sw.name='660 night only';sw.outputs[0].default_value=0.
 # Bounded all-visible physical illumination, calibrated to photo median
 # color. This branch is explicitly inferred illumination, not source texture.
 if stone is None:stone=(.60,.33,.035)
 em=n.new('ShaderNodeEmission');em.inputs['Color'].default_value=(*[srgb(x) for x in stone],1)
 # Slight directional shading, retain physical stone shading via blend.
 geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Normal'],sep.inputs[0]);absz=scalar(n,l,'ABSOLUTE',sep.outputs['Z'],0);fac=scalar(n,l,'SUBTRACT',1.,scalar(n,l,'MULTIPLY',absz,.6));weight=scalar(n,l,'MULTIPLY',fac,scalar(n,l,'MULTIPLY',sw.outputs[0],.68))
 if oldUpper:
  pos=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],pos.inputs[0]);mask=scalar(n,l,'GREATER_THAN',pos.outputs['Z'],58.1);weight=scalar(n,l,'MULTIPLY',weight,mask)
 mix=n.new('ShaderNodeMixShader');l.new(weight,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prev=mix.outputs[0]
 if key:
  t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/(key+'-night-659.png')),check_existing=True);t.image.pack();t.extension='EXTEND';e=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],e.inputs[0]);w=scalar(n,l,'MULTIPLY',t.outputs['Alpha'],scalar(n,l,'MULTIPLY',sw.outputs[0],.88));s=n.new('ShaderNodeMixShader');l.new(w,s.inputs[0]);l.new(prev,s.inputs[1]);l.new(e.outputs[0],s.inputs[2]);prev=s.outputs[0]
 l.new(prev,out.inputs['Surface'])
rows=[]
for ma in list(bpy.data.materials):
 if not ma.use_nodes or not ma.name.startswith('617 '):continue
 a=ma.name.split();key=a[1]+'-'+a[2] if len(a)>2 and a[1] in ['clock','shaft'] else None
 if key in R['faces']:col=R['faces'][key]['stoneMedianSRGB'];layer(ma,key,stone=col);rows.append([ma.name,key])
 elif key:layer(ma,stone=(.65,.35,.04));rows.append([ma.name,'inferred other side'])
 elif ma.name=='617 solid tower cornice masonry':layer(ma,stone=(.79,.43,.04));rows.append([ma.name,'inferred cornice illumination'])
# Existing lantern was deliberately retained and is attached to three legacy meshes;
# restrict lighting by world elevation, so the lower building is unaffected.
for part in [3,13,17]:
 o=bpy.data.objects.get(f'landmark 178407318 part {part}')
 if not o:continue
 for i,m in enumerate(o.data.materials):
  if not m or not m.use_nodes:continue
  ma=m.copy();ma.name=f'660 inferred lantern warm wash {part} {i}';o.data.materials[i]=ma;layer(ma,oldUpper=True,stone=(.79,.43,.025));rows.append([ma.name,'inferred upper lantern'])
# Preserve other mode materials and actual face geometry.
print('660',rows,flush=True)
if '--save660' in __import__('sys').argv:bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-660-customs-night-candidate.blend'))
