"""Apply source-gated dusk radiance as fixed UV on stair stone faces.
Physically darker granite material remains for unobserved portions and
day/night. No camera-dependent projection; no moving source person pixels.
"""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-stair-surfaces-832'
A=json.load(open(d/'bake-832-private.json'));O=np.array(A['axisOrigin']);E=np.array(A['axisE']);N=np.array(A['axisN'])
faces=A['faces'];matmap={};baseNames={'deck':'819 dark physical stair granite','tread':'819 dark physical stair granite','riser':'819 recessed dark stair riser stone'}
def color_adjust(ma,rgb,rough):
 n=ma.node_tree.nodes;b=n.get('Principled BSDF');b.inputs['Roughness'].default_value=rough;b.inputs['Base Color'].default_value=(*rgb,1)
 # Existing shader has procedural colour variation connected.
 for x in n:
  if x.type=='MIX_RGB' and x.blend_type=='MULTIPLY':x.inputs[1].default_value=(*rgb,1)
for q in faces:
 k=q['name'];typ='deck' if k=='deck' else k[:5];base=bpy.data.materials[baseNames[typ]]
 ma=base.copy();ma.name='833 solid '+k
 if typ=='tread':color_adjust(ma,(.047,.051,.057),.39)
 elif typ=='riser':color_adjust(ma,(.015,.018,.022),.45)
 else:color_adjust(ma,(.085,.091,.099),.51)
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=n.get('Material Output');src=out.inputs['Surface'].links[0].from_socket
 tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(q['texture'],check_existing=True);tex.image.pack();tex.extension='CLIP'
 uv=n.new('ShaderNodeUVMap');uv.uv_map='833 fixed metric stone';l.new(uv.outputs[0],tex.inputs[0])
 v=n.new('ShaderNodeValue');v.name='833 native dusk stone toggle';v.outputs[0].default_value=0.
 mul=n.new('ShaderNodeMath');mul.operation='MULTIPLY';l.new(tex.outputs['Alpha'],mul.inputs[0]);l.new(v.outputs[0],mul.inputs[1])
 # Radiance is not intrinsic texture and is deliberately disabled at day/night.
 em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(tex.outputs['Color'],em.inputs[0])
 mix=n.new('ShaderNodeMixShader');l.new(mul.outputs[0],mix.inputs[0]);l.new(src,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 matmap[k]=ma
rows=[]
for o in [x for x in bpy.data.objects if x.type=='MESH' and x.name in ('819 dark physical stair granite','819 recessed dark stair riser stone')]:
 me=o.data;M=o.matrix_world;uv=me.uv_layers.new(name='833 fixed metric stone')
 slots={k:len(me.materials)+i for i,k in enumerate(matmap)}
 for ma in matmap.values():me.materials.append(ma)
 counts={}
 for f in me.polygons:
  co=M@f.center;xz=np.array([co.x,-co.y]);a=float((xz-O)@E);b=float((xz-O)@N);y=co.z
  normal=M.to_3x3()@f.normal
  for q in faces:
   k=q['name'];typ='deck' if k=='deck' else k[:5]
   if o.name!=baseNames[typ] or not q['n0']-.03<=b<=q['n1']+.03:continue
   if q['kind']=='horizontal':
    if normal.z<.7 or abs(y-q['y0'])>.009 or not q['a0']-.012<=a<=q['a1']+.012:continue
   else:
    if np.dot([normal.x,-normal.y],E)<.7 or abs(a-q['a0'])>.008 or not q['y0']-.012<=y<=q['y1']+.012:continue
   f.material_index=slots[k];counts[k]=counts.get(k,0)+1
   for j in f.loop_indices:
    v=M@me.vertices[me.loops[j].vertex_index].co;xz=np.array([v.x,-v.y]);av=float((xz-O)@E);nv=float((xz-O)@N)
    u=(nv-q['n0'])/(q['n1']-q['n0']);w=(av-q['a0'])/(q['a1']-q['a0']) if q['kind']=='horizontal' else (v.z-q['y0'])/(q['y1']-q['y0'])
    uv.data[j].uv=(u,w)
   break
 rows.append({'object':o.name,'mappedFaces':counts})
# Visible nosing is physically dark stone, not a white painted stripe.
lip=bpy.data.materials.get('819 worn grey nosing')
if lip:color_adjust(lip,(.072,.080,.088),.44)
r={'objects':rows,'mappedFacesTotal':sum(sum(q['mappedFaces'].values()) for q in rows),'strictSourceTexels':sum(q['strictCorroboratedPixels'] for q in faces),'limits':'Fixed UV source-only dusk overlay with unobserved darker PBR stone in all modes. Intrinsic granite albedo and light intensity remain estimated, not measured.'};(d/'apply-833-public.json').write_text(json.dumps(r,indent=2));print('833',r,flush=True)
