"""Optional tone variation for fictional CC0 visitors from an aggregate
training-only garment-tone palette. Share meshes and textures, never alter
skin/hair/eyes or reproduce an individual. Upper garment only, no pose change."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-anonymous-wardrobe-palette-private.json'));bins=D['bins'];assert len(bins)==6 and D['aggregateTorsoSamples']>=40
 prob=np.array([v['count'] for v in bins],float);prob/=prob.sum();rng=np.random.default_rng(1246);obs=sorted([o for o in bpy.context.scene.objects if o.name.startswith('2004 optional anonymous CC0 visitor')],key=lambda o:o.name);assert obs
 variants={};counts=np.zeros(len(bins),int);changed=0;slots=0;seen=set()
 for o in obs:
  ix=int(rng.choice(len(bins),p=prob));counts[ix]+=1
  if ix==0:continue
  has=False
  for s in o.material_slots:
   m=s.material
   if not m or not m.use_nodes or 'casualsuit' not in m.name.lower():continue
   seen.add(m.name);key=(m.name,ix)
   if key not in variants:
    mm=m.copy();mm.name=f'2004 fictional wardrobe {bins[ix]["name"]} {m.name}';N,L=mm.node_tree.nodes,mm.node_tree.links
    nchanged=0
    for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
     c=p.inputs['Base Color']
     if not c.is_linked:continue
     original=c.links[0].from_socket
     gray=N.new('ShaderNodeRGBToBW');L.new(original,gray.inputs[0]);detail=N.new('ShaderNodeMapRange');detail.clamp=True;detail.inputs['From Min'].default_value=.015;detail.inputs['From Max'].default_value=.42;detail.inputs['To Min'].default_value=.50;detail.inputs['To Max'].default_value=1.28;L.new(gray.outputs[0],detail.inputs['Value'])
     col=N.new('ShaderNodeMixRGB');col.blend_type='MULTIPLY';col.inputs[0].default_value=1.;col.inputs[1].default_value=(*bins[ix]['linearColor'],1.);L.new(detail.outputs[0],col.inputs[2])
     co=N.new('ShaderNodeTexCoord');sep=N.new('ShaderNodeSeparateXYZ');L.new(co.outputs['Generated'],sep.inputs[0]);z=N.new('ShaderNodeMapRange');z.clamp=True;z.inputs['From Min'].default_value=.46;z.inputs['From Max'].default_value=.58;z.inputs['To Min'].default_value=0.;z.inputs['To Max'].default_value=.76;L.new(sep.outputs['Z'],z.inputs['Value'])
     mix=N.new('ShaderNodeMixRGB');L.new(z.outputs[0],mix.inputs[0]);L.new(original,mix.inputs[1]);L.new(col.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],c);nchanged+=1
    assert nchanged;variants[key]=mm
   s.link='OBJECT';s.material=variants[key];has=True;slots+=1
  if has:changed+=1
 assert changed>0,('No verified casual garment material slots',len(obs))
 bpy.context.view_layer.update()
 return dict(visitors=len(obs),changedVisitors=changed,changedSlots=slots,reusedColorVariants=len(variants),aggregateTrainingSamples=D['aggregateTorsoSamples'],fictionalBinDraws=counts.tolist(),limits='Original CC0 visitor mesh instances, aggregate fictional garment palette only; skin/hair/eyes unchanged, upper garment tone approximation; no person likeness or movement.')
