"""Actual depth-gated photographic foliage radiance on a bounded 3D measured-
neighborhood shell. Preserve existing botanical leaves and supported twigs.
Only assigned facets with training color evidence are instantiated. Unseen
pixels remain transparent; no whole-tree photographic cards.
"""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'central-canopy-739';C=np.load(p/'central-canopy-738/canopy-core-private.npz');A=np.load(d/'assignment-private.npz');r=json.load(open(d/'bake-report-private.json'));V=C['vertices'];F=C['quads'];ids=np.where(A['assignment']>=0)[0];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);margin=np.interp(V[:,2],E[:,0],E[:,1])+np.interp(V[:,2],E[:,0],E[:,2])-V[:,0];assert margin.min()>.2,float(margin.min())
B=V[:,[0,2,1]].copy();B[:,1]*=-1;me=bpy.data.meshes.new('742 depth-bounded central foliage surface');me.from_pydata(B.tolist(),[],F[ids].tolist());me.update();o=bpy.data.objects.new('742 central actual foliage surface',me);bpy.context.collection.objects.link(o)
W,H=r['atlasSize'];T=r['tileSize'];pad=r['padding'];cols=r['cols'];step=T+2*pad;uv=me.uv_layers.new(name='739 actual source UV')
for i,poly in zip(ids,me.polygons):
 c=i%cols;rr=i//cols;u0=(c*step+pad+.5)/W;u1=(c*step+pad+T-.5)/W;v0=1-(rr*step+pad+T-.5)/H;v1=1-(rr*step+pad+.5)/H
 for li,xy in zip(poly.loop_indices,[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]):uv.data[li].uv=xy
ma=bpy.data.materials.new('742 central photograph-supported foliage surface');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/'canopy-native-radiance-atlas.png'));im.image.pack();im.interpolation='Linear';im.extension='CLIP';u=n.new('ShaderNodeUVMap');u.uv_map=uv.name;l.new(u.outputs['UV'],im.inputs['Vector'])
# Source dusk radiance is not intrinsic leaf albedo. Only the dusk mode
# uses actual radiance directly. Day/night mode remains physically shaded
# and subdued, with conservative blend toward natural leaf material.
mult=n.new('ShaderNodeMixRGB');mult.blend_type='MULTIPLY';mult.inputs[0].default_value=1.;l.new(im.outputs['Color'],mult.inputs[1]);mult.inputs[2].default_value=(5.,5.,5.,1.);mix=n.new('ShaderNodeMixRGB');mix.inputs[0].default_value=.70;mix.inputs[1].default_value=(.047,.065,.022,1.);l.new(mult.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.88
em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);em.inputs['Strength'].default_value=1.;sw=n.new('ShaderNodeValue');sw.name='742 measured dusk foliage';sw.outputs[0].default_value=0.;q=n.new('ShaderNodeMixShader');l.new(sw.outputs[0],q.inputs[0]);l.new(bs.outputs[0],q.inputs[1]);l.new(em.outputs[0],q.inputs[2])
tr=n.new('ShaderNodeBsdfTransparent');a=n.new('ShaderNodeMath');a.operation='MULTIPLY';l.new(im.outputs['Alpha'],a.inputs[0]);a.inputs[1].default_value=.93;f=n.new('ShaderNodeMixShader');l.new(a.outputs[0],f.inputs[0]);l.new(tr.outputs[0],f.inputs[1]);l.new(q.outputs[0],f.inputs[2]);l.new(f.outputs[0],out.inputs['Surface']);me.materials.append(ma)
rep={'assignedFacets':len(ids),'sourceTexels':r['sourceNativeTexelsResampled'],'medianSourceDepthResidualM':r['medianSourceDepthResidualM'],'minimumWestOfWalkEnvelopeM':float(margin.min()),'limits':'Actual depth/semantic-gated training source color on an approximate 3D core, per-facet feathered alpha. Preserves physical outer leaves and no unsupported canopy fill. Needs actual comparison at translated positions.'};(d/'scene-742-public.json').write_text(json.dumps(rep,indent=2));print('742',rep,flush=True)
