"""Two source-consensus appearance trials on exactly the same current ground.
No altered walk elevation or new collision surface; transparent where unknown.
"""
import bpy,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'lower-plaza-visibility-native-private.npz');x,z=Q['gridX'],Q['gridZ'];y=Q['actualHeight'];k=Q['materialKind'];s=bpy.context.scene;H,W=x.shape
# Use the actual ground elevations and only connect compatible local cells.
# At alpha-zero texels the original physical stone is visible.
good=k>0;verts=np.stack([x,-z,np.nan_to_num(y,nan=-8.)+.018],2).reshape(-1,3);faces=[]
for j in range(H-1):
 for i in range(W-1):
  if not good[j:j+2,i:i+2].all():continue
  if np.ptp(y[j:j+2,i:i+2])>.15:continue
  q=j*W+i;faces.append((q,q+W,q+W+1,q+1))
faces=np.array(faces,np.int32);sel,inv=np.unique(faces,return_inverse=True);v=verts[sel];F=inv.reshape(-1,4)
mesh=bpy.data.meshes.new('1990 lower plaza actual terrain phototexture mesh');mesh.from_pydata(v.tolist(),[],F.tolist());mesh.update()
ob=bpy.data.objects.new('1990 lower plaza calibrated observed surface',mesh);s.collection.objects.link(ob);uv=mesh.uv_layers.new(name='Current terrain XZ native atlas');fine=np.load(O/'lower-plaza-visibility-refined-private.npz');fh,fw=fine['gridX'].shape;scale=int(fine['refinement']);uvs=np.c_[((sel%W)*scale+.5)/fw,1-((sel//W)*scale+.5)/fh]
for face in mesh.polygons:
 for loop in face.loop_indices:uv.data[loop].uv=uvs[mesh.loops[loop].vertex_index]
m=bpy.data.materials.new('1990 lower plaza observed alpha and physical mix');m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
tex=n.new('ShaderNodeTexImage');tex.name='Source consensus atlas';tex.image=bpy.data.images.load(str(O/'lower-plaza-actual-observed-private.png'));tex.extension='CLIP';tex.interpolation='Linear';alt=bpy.data.images.load(str(O/'lower-plaza-alternate-observed-private.png'))
b=n.new('ShaderNodeBsdfPrincipled');L.new(tex.outputs['Color'],b.inputs['Base Color']);b.inputs['Roughness'].default_value=.79
em=n.new('ShaderNodeEmission');L.new(tex.outputs['Color'],em.inputs['Color']);blend=n.new('ShaderNodeMixShader');blend.name='Photo-physical balance';blend.inputs[0].default_value=.78;L.new(b.outputs[0],blend.inputs[1]);L.new(em.outputs[0],blend.inputs[2])
tr=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');L.new(tex.outputs['Alpha'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(blend.outputs[0],mix.inputs[2]);out=n.new('ShaderNodeOutputMaterial');L.new(mix.outputs[0],out.inputs['Surface']);mesh.materials.append(m)
# Keep alternate atlas packed with fake user to allow test in fresh process.
alt.use_fake_user=True;bpy.context.view_layer.update();bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all()
(R:=O/'lower-plaza-build-public.json').write_text(json.dumps({'limits':'Exact current terrain elevation plus 18 mm anti-z-fight offset; connects only compatible local cells. Transparent unknown. Dusk source appearance partially emissive, not physically calibrated reflectance. Alternate photo projection not alternate geometry.','vertices':len(v),'quads':len(F),'textureSize':[fw,fh],'areaApproxM2':len(F)*float(Q['spacing'])**2},indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-1990-trial.blend'))
