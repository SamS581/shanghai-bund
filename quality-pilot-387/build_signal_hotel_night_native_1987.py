"""Night-mode hotel: exact connected corrected physical geometry and separate
historical CC BY-SA night textures, current branding private alpha layer.
Test actual reserved positions and translated walking-height views. The
historical photo itself is training reference, not an independent holdout.
"""
import bpy,numpy as np,json,time,hashlib
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;cam=s.camera;rows=json.load(open(R/'hotel-wall-reserve-camera-private.json'));src=R/'signal-dusk-adjacent-shared-1986-selected.blend';old=bpy.context.scene.objects['1759 Oriental Hotel native geometry constrained exterior']
q=np.load(R/'hotel-roof-anchored-hotel-physical-private.npz');a=np.array([old.matrix_world@v.co for v in old.data.vertices]);assert np.allclose(a,q['oldVertices'],atol=.0002)
oldworld=q['oldVertices'];newworld=q['newVertices'];inv=old.matrix_world.inverted()
def move(on):
 for v,p in zip(old.data.vertices,newworld if on else oldworld):v.co=inv@Vector(p)
 old.data.update()
def isplate(n):return n.startswith(('1760 fixed supported hotel wall','1986 actual upper crown native face'))
with bpy.data.libraries.load(str(src),link=False) as (a,b):b.objects=[n for n in a.objects if isplate(n)]
parts=b.objects;assert len(parts)==6
for o in parts:s.collection.objects.link(o)
def material(name,file,weight=.7,alpha=True):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;n.clear();l=m.node_tree.links;i=n.new('ShaderNodeTexImage');i.image=bpy.data.images.load(str(file));i.extension='CLIP';i.interpolation='Linear';bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Roughness'].default_value=.83;bs.inputs['Specular IOR Level'].default_value=.2;l.new(i.outputs['Color'],bs.inputs['Base Color']);em=n.new('ShaderNodeEmission');l.new(i.outputs['Color'],em.inputs['Color']);mix=n.new('ShaderNodeMixShader');mix.name='Photo-physical balance';mix.inputs[0].default_value=weight;l.new(bs.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);out=n.new('ShaderNodeOutputMaterial')
 if alpha:
  t=n.new('ShaderNodeBsdfTransparent');a=n.new('ShaderNodeMixShader');l.new(i.outputs['Alpha'],a.inputs[0]);l.new(t.outputs[0],a.inputs[1]);l.new(mix.outputs[0],a.inputs[2]);l.new(a.outputs[0],out.inputs[0])
 else:l.new(mix.outputs[0],out.inputs[0])
 return m
mats=[];sign=None
for o in parts:
 if o.name.startswith('1760 '):
  key=o.name.split('[')[1].split(']')[0].replace(', ','-');file=R/f'hotel-2019-night-{key}-direct-bounded-reference-private.png';m=material('1987 CC BY-SA historic night wall '+key,file,.78,False);o.data.materials[0]=m;mats.append(m)
  if key=='9-10':
   me=o.data.copy();sign=bpy.data.objects.new('1987 current photographed Maxx sign independent alpha layer',me);s.collection.objects.link(sign);sign.matrix_world=o.matrix_world.copy();norm=Vector(np.load(R/'hotel-corrected-wall-9-10-visibility-private.npz')['normal'][[0,2,1]]*[1,-1,1]);sign.location+=norm*.022;sign.data.materials[0]=material('1987 private current sign alpha night',R/'hotel-current-branding-transparent-private.png',.08,True)
 else:
  k=int(o.name[-1]);m=material('1987 CC BY-SA historic night crown '+str(k),R/f'hotel-2019-night-crown-{k}-direct-reference-private.png',.78,False);o.data.materials[0]=m;mats.append(m)
assert sign
parts.append(sign)
def variant(what):
 move(what!='prior')
 for o in parts:o.hide_render=what in ('prior','shape')
 for m in mats:m.node_tree.nodes['Photo-physical balance'].inputs[0].default_value=.78 if what!='diffuse' else .15
 bpy.context.view_layer.update()
variant('historic')
# The 2019 source directly shows the gold roof fascia illumination.
# Only existing narrow elevated vertical roof-slab sides become emitters;
# roof top and generic walls retain their mode-specific physical materials.
idx=[i for i,m in enumerate(old.data.materials) if 'roof slab' in m.name.lower()]
fascia=[]
if idx:
 m=bpy.data.materials.new('1987 observed golden fascia color inferred strength');m.use_nodes=True;n=m.node_tree.nodes;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.50,.23,.065,1);bs.inputs['Roughness'].default_value=.65;bs.inputs['Emission Color'].default_value=(1.0,.45,.065,1);bs.inputs['Emission Strength'].default_value=1.8;old.data.materials.append(m);newidx=len(old.data.materials)-1
 for p in old.data.polygons:
  if p.material_index not in idx:continue
  z=np.array([(old.matrix_world@old.data.vertices[v].co).z for v in p.vertices]);norm=old.matrix_world.to_3x3()@p.normal
  if z.mean()>=69.0 and abs(norm.z)<.35 and np.ptp(z)<1.2:
   p.material_index=newidx;fascia.append(p.index)
 print('GOLDEN FASCIA',len(fascia),flush=True)
(R/'hotel-night-native-build-public.json').write_text(json.dumps({'limits':'Historic 2019 actual night photographs bounded on same six fixed physical plates, not a present-day illumination or brightness measurement. Gold physical fascia emission inferred from visible night source, other lighting retained.','source':'David Zhang https://commons.wikimedia.org/wiki/File:Bund,_Shanghai_night_panorama.jpg','license':'CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/','physicalVertices':len(newworld),'samePhotoPlates':6,'historicallyInferredRoofFasciaFaces':len(fascia),'photoPhysicalMix':.78},indent=2))
assert np.allclose(np.array([old.matrix_world@v.co for v in old.data.vertices]),newworld,atol=.0002)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-night-native-hotel-1987-trial.blend'))
print('SAVED EXACT CORRECTED NIGHT PHYSICAL SCENE',len(newworld),len(parts),flush=True)
