"""Apply conservative coherent Union correction and separate Gaodeng
building candidate. Waldorf and Bund Center preserved, no east expansion.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Matrix,Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-landmark-alignment-candidate-1687';O=J/'signal-aligned-landmarks-1688';O.mkdir(exist_ok=True)
s=bpy.context.scene;alignment=json.load(open(A/'existing-model-alignment-public.json'))['Union'];alt=alignment['alternatives'][0]
dx,_,dz=alt['worldTranslationXYZlocal'];h=alt['verticalHeightScaleFromBase'];base=alignment['baseY']
T=Matrix.Translation((dx,-dz,0))@Matrix.Translation((0,0,base))@Matrix.Diagonal((1,1,h,1))@Matrix.Translation((0,0,-base))
union=[o for o in s.objects if o.type=='MESH' and o.name.startswith('921 Union')]
for ob in union:ob.matrix_world=T@ob.matrix_world
# Separate Gaodeng mapped envelope with photo-fit eave height. Detailed
# candidate geometry can be provided by independent alignment worker;
# fallback only explicit physical polygon solid with roof and wall material.
g=json.load(open(A/'gaodeng-envelope-public.json'));p=np.array(g['candidateFootprintXZ']);y0=g['baseYInferred'];y1=g['buildingEaveTopYLocal']
# Hide exactly the original mapped building proxy, if it exists. Never
# delete nearby actual buildings or change the historic/upper walking deck.
hidden=[]
for ob in s.objects:
 if ob.type=='MESH' and '378107238' in ob.name and not ob.hide_render:
  ob.hide_render=True;hidden.append(ob.name)
def world(v):return (float(v[0]),-float(v[2]),float(v[1]))
def mat(name,color,rough):
 m=bpy.data.materials.new(name);m.use_nodes=True;q=m.node_tree.nodes.get('Principled BSDF');q.inputs['Base Color'].default_value=(*color,1);q.inputs['Roughness'].default_value=rough;return m
geo=np.load(A/'gaodeng-physical-envelope-v1-private.npz');meta=json.load(open(A/'gaodeng-physical-envelope-v1-public.json'));V,F,M=geo['V'],geo['F'],geo['M'];floors=16
me=bpy.data.meshes.new('Gaodeng distinct source-aligned six-edge mapped candidate');me.from_pydata([world(v)for v in V],[],F.tolist());me.update();ob=bpy.data.objects.new('1688 Gaodeng mapped physical facade envelope',me);s.collection.objects.link(ob)
for q in meta['materials']:me.materials.append(mat(q['name'],q['rgb'],q['roughness']))
me.polygons.foreach_set('material_index',M.astype(np.int32));uv=me.uv_layers.new(name='Physical surface UV');uv.data.foreach_set('uv',geo['UV'].astype(np.float32).ravel())
r={'unionObjects':len(union),'unionCorrection':alt,'gaodengIdentity':g['identity'],'gaodengCandidateFootprintXZ':p.tolist(),'gaodengInferredHeightM':y1-y0,'gaodengKnownMapLevelCount':floors,'gaodengPolygons':len(F),'hiddenExactGaodengProxy':hidden,'preservedWaldorf':True,'preservedBundCenter':True,'limits':'Upper envelope photometrically fit from registered imagery, no surveyed heights. Width fixed Union trial; Gaodeng actual identity separated from Waldorf. Facade grid and unseen sides inferred. Native source textures only after physical depth gate recalculation.'};(O/'aligned-geometry-public.json').write_text(json.dumps(r,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-aligned-landmarks-1688.blend'));print('created',len(F),'union',len(union),'hidden',hidden)
