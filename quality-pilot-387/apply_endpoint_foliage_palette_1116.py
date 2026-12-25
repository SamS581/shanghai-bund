"""Physical near-silhouette foliage test. Color anchoring from stereo-matched
training photo radiance; dark clustered interior is inferred, conservative
inside corroborated voxel envelopes. No added geometry beyond leaf voxels.
Dusk only, reversibly applied after bounded 1089 foliage replacement."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/endpoint-surface-1052';d=p/'foliage-palette-1115';rng=np.random.default_rng(1116)
D=np.load(d/'south-palette-1115-private.npz');S=np.load(p/'foliage-depth-1088/south-crown-voxels-1088-private.npz');V=D['positions'];sup=S['support'];assert np.array_equal(V,S['positions']);valid=D['qualified'];rgb=D['rgb'].copy();rgb[~valid]=np.median(rgb[valid],axis=0)
# Observed camera radiance -> bounded reflectance proxy. Illumination and
# camera response unknown. Preserve chromaticity, use a fixed inferred gain.
lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);albedo=np.clip(lin*2.4,.008,.23)
# Quantize into 24 physically shaded materials without increasing draw cost.
cent=albedo[np.linspace(0,len(albedo)-1,24).astype(int)].copy()
for _ in range(12):
 ix=np.argmin(((albedo[:,None]-cent[None])**2).sum(2),axis=1)
 for j in range(len(cent)):
  a=albedo[ix==j]
  if len(a):cent[j]=np.median(a,axis=0)
leaf=bpy.data.objects['1089 south source-voxel foliage'];me=leaf.data;assert len(me.polygons)==int((7+np.minimum(sup,12)).sum());mats=[]
for i,c in enumerate(cent):
 m=bpy.data.materials.new('1116 dusk source-anchored leaf '+str(i));m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;B=n.get('Principled BSDF');B.inputs['Base Color'].default_value=(*c,1);B.inputs['Roughness'].default_value=.86;B.inputs['Subsurface Weight'].default_value=.02;mats.append(m)
old=len(me.materials);[me.materials.append(m) for m in mats];mi=np.repeat(ix+old,7+np.minimum(sup,12));me.polygons.foreach_set('material_index',mi);me.update()
# Only interior corroborated voxels: at least three adjacent qualifying
# 0.75m cells. Small irregular clusters inside voxel, not a sealed surface.
grid=np.rint((V-.375)/.75).astype(int);seen=set(map(tuple,grid));N=[]
for x in grid:
 N.append(sum(tuple(x+v) in seen for v in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]))
N=np.asarray(N);keep=valid&(sup>=4)&(N>=3)
gold=(1+math.sqrt(5))/2;ICO=np.array([(-1,gold,0),(1,gold,0),(-1,-gold,0),(1,-gold,0),(0,-1,gold),(0,1,gold),(0,-1,-gold),(0,1,-gold),(gold,0,-1),(gold,0,1),(-gold,0,-1),(-gold,0,1)],'f8');ICO/=np.linalg.norm(ICO,axis=1,keepdims=True)
F0=np.array([(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)])
verts=[];faces=[];ids=[];count=0
for i in np.flatnonzero(keep):
 center=V[i][[0,2,1]]*[1,-1,1];K=1 if N[i]<5 else 2
 for j in range(K):
  # smaller dense interior clusters, ordinary leaf quads remain exterior.
  R,_=np.linalg.qr(rng.normal(size=(3,3)));r=rng.uniform(.19,.30) if K==1 else rng.uniform(.145,.235)
  P=(ICO@R)*r*rng.uniform(.78,1.12,(12,1))+rng.uniform(-.06,.06,(1,3));P=np.clip(P,-.36,.36)+center
  verts.extend(P.tolist());faces.extend((F0+count*12).tolist());ids.extend([int(ix[i])]*20);count+=1
mesh=bpy.data.meshes.new('1116 bounded crown interiors');mesh.from_pydata(verts,[],faces);mesh.update();ob=bpy.data.objects.new('1116 inferred opaque foliage interior',mesh);bpy.context.collection.objects.link(ob)
for i,c in enumerate(cent):
 m=bpy.data.materials.new('1116 interior cluster '+str(i));m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;B=n.get('Principled BSDF');B.inputs['Base Color'].default_value=(*(c*.63),1);B.inputs['Roughness'].default_value=.96
 geo=n.new('ShaderNodeNewGeometry');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=28.;tex.inputs['Detail'].default_value=2.;l.new(geo.outputs['Position'],tex.inputs['Vector']);b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.45;b.inputs['Distance'].default_value=.025;l.new(tex.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],B.inputs['Normal']);mesh.materials.append(m)
mesh.polygons.foreach_set('material_index',ids);mesh.update();prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);ob.hide_render=mode!='dusk'
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1116-public.json').write_text(json.dumps({'recoloredLeafQuads':len(me.polygons),'qualifiedSourcePaletteVoxels':int(valid.sum()),'interiorEligibleVoxels':int(keep.sum()),'inferredClusters':count,'inferredClusterTriangles':len(faces),'materials':len(mats),'limits':'Dusk-only observed color as inferred reflectance, physical leaves modeled. Interior clumps strictly inside supported voxels, not measured geometry. No north change or navigation expansion; independent actual render required.'},indent=2));print('1116 bounded foliage palette',len(me.polygons),count,len(faces),flush=True)
