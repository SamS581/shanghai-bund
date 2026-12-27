"""Two physical lower-plaza paving alternatives on the same unchanged geometry.
One inferred source-informed paver layout; one adjusted CC0 scanned material.
"""
import bpy,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';T=Path.cwd()/'quality-pilot-387/cc0-plaza-materials-1990';ob=bpy.data.objects['1990 lower plaza calibrated observed surface'];mesh=ob.data;orig=mesh.materials[0];orig.use_fake_user=True
# New material UV for repeating licensed scanned stone at stated 1.5m size.
uv=mesh.uv_layers.new(name='Rotated physical 1.5m scanned pavement');theta=np.deg2rad(139);P=np.array([ob.matrix_world@v.co for v in mesh.vertices]);x=P[:,0]-P[:,0].min();z=-P[:,1]-(-P[:,1]).min()
co=np.c_[(x*np.cos(theta)+z*np.sin(theta))/1.5,(-x*np.sin(theta)+z*np.cos(theta))/1.5]
for f in mesh.polygons:
 for l in f.loop_indices:uv.data[l].uv=co[mesh.loops[l].vertex_index]
# Actual ground mesh shared; both are physically shaded, no new geometry.
def make(name,paths,uvname,scan=False):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
 uv=n.new('ShaderNodeUVMap');uv.uv_map=uvname;b=n.new('ShaderNodeBsdfPrincipled');b.inputs['Specular IOR Level'].default_value=.26
 def img(path,non=False):
  t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(path));t.extension='REPEAT' if scan else 'EXTEND';t.interpolation='Linear'
  if non:t.image.colorspace_settings.name='Non-Color'
  L.new(uv.outputs[0],t.inputs['Vector']);return t
 d=img(paths[0]);L.new(d.outputs['Color'],b.inputs['Base Color']);r=img(paths[1],True);L.new(r.outputs[0],b.inputs['Roughness']);h=img(paths[2],True);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.45;bump.inputs['Distance'].default_value=.013 if not scan else .007;L.new(h.outputs[0],bump.inputs['Height'])
 if scan:
  t=img(paths[3],True);normal=n.new('ShaderNodeNormalMap');normal.uv_map=uvname;normal.inputs['Strength'].default_value=.75;L.new(t.outputs[0],normal.inputs['Color']);L.new(normal.outputs[0],bump.inputs['Normal'])
 L.new(bump.outputs[0],b.inputs['Normal']);out=n.new('ShaderNodeOutputMaterial');L.new(b.outputs[0],out.inputs['Surface']);m.use_fake_user=True;return m
p=make('1990 lower plaza inferred PBR pavers',[O/'lower-plaza-pbr-base-private.png',O/'lower-plaza-pbr-rough-private.png',O/'lower-plaza-pbr-height-private.png'],'Current terrain XZ native atlas')
q=make('1990 lower plaza CC0 scanned PBR pavers',[T/'pavement_01_diff_source_tinted_2k.jpg',T/'pavement_01_rough_2k.jpg',T/'pavement_01_disp_2k.jpg',T/'pavement_01_nor_gl_2k.jpg'],'Rotated physical 1.5m scanned pavement',True)
mesh.materials[0]=p
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-pbr-1990-trial.blend'))
(O/'lower-plaza-pbr-trial-public.json').write_text(json.dumps({'limits':'Same current physical geometry and 18 mm offset. Source-informed inferred texture versus color-adjusted representative licensed scan; no source view used as exact texture here.','scanSource':'https://polyhaven.com/a/pavement_01','license':'CC0','assetSizeM':[1.5,1.5],'materials':['source-informed paver pattern','adjusted scanned CC0 texture']},indent=2))
