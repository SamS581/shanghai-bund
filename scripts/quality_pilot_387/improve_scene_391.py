"""Physical candidate: repair far-depth mesh connectivity; add fixed north/south
native texture meshes. Water uses physically shaded multiscale ripples. Compare
actual independent views, do not deploy unchecked."""
import bpy,json,sys,numpy as np
from pathlib import Path
root=Path.cwd();out=root/'quality-pilot-387';scene=bpy.context.scene
def B(p):return (float(p[0]),float(-p[2]),float(p[1]))
def mesh(name,q,mat):
 a=bpy.data.meshes.new(name);a.from_pydata([B(x) for x in q['positions']],[],q['triangles']);a.update();obj=bpy.data.objects.new(name,a);bpy.context.collection.objects.link(obj);a.materials.append(mat)
 u=a.uv_layers.new(name='UVMap')
 indices=np.empty(len(a.loops),dtype='i4');a.loops.foreach_get('vertex_index',indices);u.data.foreach_set('uv',q['uv'][indices].astype('f4').ravel())
 return obj
old=bpy.data.objects['fixed source-material far skyline depth mesh'];material=old.data.materials[0];q=np.load(out/'skyline-anchor/skyline-stitched-mesh.npz');bpy.data.objects.remove(old,do_unlink=True);mesh('fixed source-material far skyline depth mesh',q,material)
for k in ['north','south']:
 mat=material.copy();mat.name='fixed '+k+' native far-city radiance';node=next(x for x in mat.node_tree.nodes if x.type=='TEX_IMAGE');node.image=bpy.data.images.load(str(out/'longitudinal'/f'{k}-color.png'),check_existing=True)
 o=mesh('fixed longitudinal city '+k,np.load(out/'longitudinal'/f'{k}-mesh.npz'),mat)
 o['scope']='Fixed training view and inferred far depth geometry'
# Add larger irregular waves as well as micro detail, using world position in meters.
mat=bpy.data.materials['rough Huangpu water'];n=mat.node_tree.nodes;l=mat.node_tree.links;p=n.get('Principled BSDF');coord=n.new('ShaderNodeTexCoord');vec=n.new('ShaderNodeVectorMath');vec.operation='MULTIPLY';vec.inputs[1].default_value=(.45,1.65,1.0);l.new(coord.outputs['Object'],vec.inputs[0])
big=n.new('ShaderNodeTexNoise');big.inputs['Scale'].default_value=1.1;big.inputs['Detail'].default_value=2.5;big.inputs['Roughness'].default_value=.62;l.new(vec.outputs[0],big.inputs['Vector'])
coarse=n.new('ShaderNodeBump');coarse.inputs['Distance'].default_value=.075;coarse.inputs['Strength'].default_value=.8;l.new(big.outputs['Fac'],coarse.inputs['Height'])
fine=next(x for x in n if x.type=='BUMP' and x!=coarse);fine.inputs['Distance'].default_value=.011;fine.inputs['Strength'].default_value=.58;l.new(coarse.outputs['Normal'],fine.inputs['Normal']);l.new(fine.outputs['Normal'],p.inputs['Normal'])
rr=n.new('ShaderNodeMapRange');rr.inputs['From Min'].default_value=.1;rr.inputs['From Max'].default_value=.9;rr.inputs['To Min'].default_value=.12;rr.inputs['To Max'].default_value=.29;l.new(big.outputs['Fac'],rr.inputs[0]);l.new(rr.outputs[0],p.inputs['Roughness']);p.inputs['Base Color'].default_value=(.075,.083,.075,1)
# Prevent unnaturally saturated emissive shape in the daytime/dusk street.
for key,strength in [('installation exterior cyan display',.25),('installation amber illuminated interior',.42),('installation continuous light rim',.75)]:
 p=bpy.data.materials[key].node_tree.nodes.get('Principled BSDF');p.inputs['Emission Strength'].default_value=strength
scene.cycles.samples=24
bpy.ops.wm.save_as_mainfile(filepath=str(out/'quality-pilot-391-candidate.blend'))
# Smaller drafts first; high-res verification only after inspection.
s=(out/'render_benchmark.py').read_text().replace("name=f'final-","name=f'candidate391-").replace("benchmark-render-report.json","benchmark-391-report.json").replace('768,64','512,16').replace('768,32','512,16').replace('768,48','512,16').replace('768,40','512,16')
exec(compile(s,str(out/'render_benchmark.py'),'exec'))
