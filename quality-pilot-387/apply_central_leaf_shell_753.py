"""Build physical 3D curved leaves on supported foliage-core locations.
Reproducible meshes, no photographic quads or billboard shell. The
leaf appearance approximates observed dusk color, with physical day/night
material variation. Existing branches/physical trees retained."""
import bpy,numpy as np,math,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/central-canopy-739';A=np.load(p/'physical-leaf-centers-753-private.npz');pos=A['positions'];rgb=A['rgb'].astype('f4')/255;N=A['normals'];lens=A['lengthM'];rng=np.random.default_rng(754);M=len(pos)
# Leaf random orientation includes tilt away from underlying support surface.
N=N+rng.normal(0,.75,N.shape);N/=np.linalg.norm(N,axis=1,keepdims=True);u=rng.normal(size=N.shape);u-=N*(u*N).sum(1,keepdims=True);u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-7);v=np.cross(N,u);L=lens[:,None];width=L*rng.uniform(.47,.69,(M,1));curve=L*rng.uniform(.07,.14,(M,1))
P=np.stack([pos-u*L*.5,pos-u*L*.27-v*width*.4,pos+u*L*.23-v*width*.5,pos+u*L*.5,pos+u*L*.23+v*width*.5,pos-u*L*.27+v*width*.4,pos+N*curve],axis=1);P=P[:,:,[0,2,1]];P[:,:,1]*=-1
# 6 triangles support a gently curved, complete physical leaf, actual color
# quantized to 18 tone bins from training texture; not a plane image map.
V=P.reshape(-1,3).astype('f4');poly=(np.arange(M)[:,None,None]*7+np.array([[0,1,6],[1,2,6],[2,3,6],[3,4,6],[4,5,6],[5,0,6]])[None]).reshape(-1,3).astype('i4')
# Direct dusk radiance mix selected conservatively; convert srgb to linear.
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
Y=rgb@np.array([.2126,.7152,.0722]);qs=np.quantile(Y,np.linspace(0,1,7));sat=np.clip((rgb[:,0]-rgb[:,1])/(np.maximum(Y,.04)),-.3,1.5);ch=np.digitize(sat,[-.02,.40]);tone=np.clip(np.digitize(Y,qs[1:-1]),0,5);idx=tone*3+ch;materials=[]
for i in range(18):
 sel=idx==i;rad=np.median(rgb[sel],axis=0) if sel.any() else np.median(rgb,axis=0);r0=lin(rad);ma=bpy.data.materials.new('753 physical leaf tone '+str(i));ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');base=np.clip(r0*5.0+np.array([.011,.018,.004]),.006,.18);bs.inputs['Base Color'].default_value=(*base,1);bs.inputs['Roughness'].default_value=.85;em=n.new('ShaderNodeEmission');em.inputs['Color'].default_value=(*r0,1);em.inputs['Strength'].default_value=1.;sw=n.new('ShaderNodeValue');sw.name='753 training leaf dusk';sw.outputs[0].default_value=0.;q=n.new('ShaderNodeMixShader');l.new(sw.outputs[0],q.inputs[0]);l.new(bs.outputs[0],q.inputs[1]);l.new(em.outputs[0],q.inputs[2]);l.new(q.outputs[0],out.inputs['Surface']);materials.append(ma)
# Efficient Blender foreach_set avoids converting >650k faces to Python lists.
me=bpy.data.meshes.new('753 observed supported curved leaf geometry');me.vertices.add(len(V));me.vertices.foreach_set('co',V.ravel());me.loops.add(poly.size);me.loops.foreach_set('vertex_index',poly.ravel());me.polygons.add(len(poly));me.polygons.foreach_set('loop_start',np.arange(len(poly),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(poly),3,dtype='i4'));me.update(calc_edges=True);me.validate(verbose=False)
for ma in materials:me.materials.append(ma)
me.polygons.foreach_set('material_index',np.repeat(idx.astype('i4'),6));me.polygons.foreach_set('use_smooth',np.ones(len(poly),dtype=bool));obj=bpy.data.objects.new('753 actual support physical 3D foliage core',me);bpy.context.collection.objects.link(obj)
rep={'actualPhysicalLeaves':M,'triangles':len(poly),'sourceColorToneBins':len(materials),'limits':'Physical botanical analogue individual leaves sampled within independently observed core vicinity; actual leaf colors source-derived, exact leaf shapes/branch topology inferred. No quad shell or opaque fill. Independent views still required.'};(p/'scene-753-public.json').write_text(json.dumps(rep,indent=2));print('753',rep,flush=True)
