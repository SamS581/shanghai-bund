"""Actual distant landward tower physical scene addition. Six calibrated
training sources constrain the stepped upper silhouette and observed color.
No existing mapped building is moved; unseen body/caps are inferred. Dusk
uses recorded appearance on the measured-depth surface, not a camera billboard.
Day/night are approximate physical material modes, not independently fitted."""
import bpy,numpy as np,json,sys,hashlib,os
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','dusk','night');D=json.loads((R/'missing-landward-tower-geometric-panels-private.json').read_text());P=R/('missing-landward-tower-direct-native-textures-private' if os.environ.get('BUND_TOWER_NATIVE_DIRECT')=='1' else 'missing-landward-tower-native-textures-private');s=bpy.context.scene;assert '2004 measured missing distant landward tower' not in bpy.data.objects;V=[];F=[]
for panel in D['faces']:
 base=len(V);V.extend([(float(x),-float(z),float(y))for x,y,z in panel]);F.append(tuple(range(base,len(V))))
m=bpy.data.meshes.new('Six-view source-fit faceted distant tower with inferred body closure');m.from_pydata(V,[],F);m.update();o=bpy.data.objects.new('2004 measured missing distant landward tower',m);s.collection.objects.link(o);uv=m.uv_layers.new(name='fixed geographic tower panel coordinates');
for j,role in enumerate(D['roles']):
 mat=bpy.data.materials.new(f'2004 source-constrained white blue tower panel {j} {mode}');mat.use_nodes=True;ns=mat.node_tree.nodes;L=mat.node_tree.links;b=ns.get('Principled BSDF');out=ns.get('Material Output');b.inputs['Roughness'].default_value=.65;b.inputs['Base Color'].default_value=(.40,.43,.46,1)if j not in (2,9)else(.18,.27,.34,1)
 if role=='visible' and (P/f'panel{j}.png').exists():
  tex=ns.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(P/f'panel{j}.png'),check_existing=False);tex.image.pack();tex.extension='CLIP';mix=ns.new('ShaderNodeMixRGB');mix.blend_type='MIX';mix.inputs[1].default_value=b.inputs['Base Color'].default_value;L.new(tex.outputs['Alpha'],mix.inputs[0]);L.new(tex.outputs['Color'],mix.inputs[2]);L.new(mix.outputs[0],b.inputs['Base Color'])
  if mode=='dusk':
   em=ns.new('ShaderNodeEmission');L.new(tex.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1.;a=ns.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=.88;L.new(tex.outputs['Alpha'],a.inputs[0]);sh=ns.new('ShaderNodeMixShader');L.new(a.outputs[0],sh.inputs[0]);L.new(b.outputs[0],sh.inputs[1]);L.new(em.outputs[0],sh.inputs[2]);L.new(sh.outputs[0],out.inputs['Surface'])
 m.materials.append(mat);m.polygons[j].material_index=j
 if len(m.polygons[j].loop_indices)==4:
  for k,l in enumerate(m.polygons[j].loop_indices):uv.data[l].uv=((0,0),(1,0),(1,1),(0,1))[k]
# Nothing in current scene was removed or displaced; all new faces static.
rep={'mode':mode,'faces':len(F),'vertices':len(V),'geometrySHA256':hashlib.sha256(np.array(V,dtype='<f8').tobytes()+np.array([k for f in F for k in f],dtype='<i4').tobytes()).hexdigest(),'visibleSourceTexturedPanels':sum(x=='visible'for x in D['roles']),'limits':'Physical measured upper tower silhouette and faceted source-correlated faces, inferred hidden body and rear. Dusk recorded-view appearance only on corroborated texels, approximate day/night physical color. No observed lower geometry claim.'};print(rep,flush=True);(R/f'missing-landward-tower-build-{mode}-public.json').write_text(json.dumps(rep,indent=2));bpy.context.preferences.filepaths.save_version=0
if os.environ.get('BUND_DEFER_SAVE')!='1':bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-missing-landward-tower-2004-trial.blend'),compress=False)
