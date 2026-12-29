"""Replace infill blob appearance with projected botanical detail and explicit
surface leaf facets. Actual source color on bounded inferred hull, inferred
leaves, not a survey of individual organic geometry."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(surface_only=False, porous=False):
 D=np.load(R/'original-corridor-third-canopy-hull-private.npz');A=json.load(open(R/'original-corridor-third-canopy-hull-atlas-metrics-private.json'));V=D['world'];F=D['faces'];N=len(F);assert A['faces']==N
 obj=bpy.data.objects.get('2004 third physically contiguous source canopy envelope');assert obj and len(obj.data.polygons)==N
 old=bpy.data.objects.get('2004 third real source foliage cell leaf mesh')
 if old:old.hide_render=True;old.hide_set(True)
 mesh=obj.data;mesh.materials.clear();tile=A['tileSize'];side=A['tilesPerSide'];sub=side//3;size=tile*sub;assert side==408 and tile==8
 indices=np.arange(N);r=indices//side;c=indices%side;ma=(r//sub)*3+c//sub
 for k in range(9):
  m=bpy.data.materials.new(f'2004 third canopy projected tile {k}');m.use_nodes=True;Nd,L=m.node_tree.nodes,m.node_tree.links;p=Nd.get('Principled BSDF');p.inputs['Roughness'].default_value=.76;uv=Nd.new('ShaderNodeUVMap');uv.uv_map='Source canopy tile';T=Nd.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(R/f'original-corridor-third-canopy-hull-tile-{k}-private.jpg'),check_existing=True);T.image.pack();T.extension='CLIP';L.new(uv.outputs[0],T.inputs['Vector'])
  gain=Nd.new('ShaderNodeVectorMath');gain.operation='SCALE';gain.inputs['Scale'].default_value=1.6;L.new(T.outputs[0],gain.inputs[0]);L.new(gain.outputs[0],p.inputs['Base Color'])
  # weak baked ambient compensation for source dusk reflectance, not actual tree self-light
  L.new(T.outputs[0],p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=.07
  tc=Nd.new('ShaderNodeTexCoord');n=Nd.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=50;n.inputs['Detail'].default_value=3;L.new(tc.outputs['Object'],n.inputs[0]);b=Nd.new('ShaderNodeBump');b.inputs['Strength'].default_value=.56;b.inputs['Distance'].default_value=.022;L.new(n.outputs['Fac'],b.inputs['Height']);L.new(b.outputs[0],p.inputs['Normal'])
  if porous:
   # Perforated inner foliage volume behind real detailed tree geometry;
   # no opaque dark blob at the edge. High frequency alpha is modeled.
   holes=Nd.new('ShaderNodeTexNoise');holes.inputs['Scale'].default_value=25. if porous=='source' else 13.;holes.inputs['Detail'].default_value=2.5;L.new(tc.outputs['Object'],holes.inputs[0]);cut=Nd.new('ShaderNodeMath');cut.operation='GREATER_THAN';cut.inputs[1].default_value=.49
   if porous=='source':
    Q=Nd.new('ShaderNodeTexImage');Q.image=bpy.data.images.load(str(R/f'original-corridor-third-canopy-hull-tile-{k}-mask-private.png'),check_existing=True);Q.image.colorspace_settings.name='Non-Color';Q.image.pack();L.new(uv.outputs[0],Q.inputs[0]);s=Nd.new('ShaderNodeMath');s.operation='MULTIPLY';s.inputs[1].default_value=.17;L.new(Q.outputs[0],s.inputs[0]);th=Nd.new('ShaderNodeMath');th.operation='SUBTRACT';th.inputs[0].default_value=.52;L.new(s.outputs[0],th.inputs[1]);L.new(th.outputs[0],cut.inputs[1])
   L.new(holes.outputs['Fac'],cut.inputs[0]);L.new(cut.outputs[0],p.inputs['Alpha'])
  mesh.materials.append(m)
 mesh.polygons.foreach_set('material_index',ma.astype(np.int32))
 x=(c%sub)*tile;y=(r%sub)*tile;x0=(x+1.5)/size;x1=(x+6.5)/size;y0=1-(y+1.5)/size;y1=1-(y+6.5)/size;uv=mesh.uv_layers.new(name='Source canopy tile');uv.data.foreach_set('uv',np.stack([np.c_[x0,y0],np.c_[x1,y0],np.c_[x0,y1]],1).astype(np.float32).ravel())
 if surface_only:
  bpy.context.view_layer.update();return dict(sourceAtlas=A,surfaceOnly=True,porous=porous,limits='Inferred porous interior canopy texture, detailed licensed proxy branches/leaves separate.')
 # Dense inferred leaves are located on actual hull boundary, not buried inside it.
 # Use area sampling and irregular botanical variation; replace rather than
 # add the prior sparse 134k leaf geometry to avoid memory blowup.
 rng=np.random.default_rng(1218);p=V[F];cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);area=np.linalg.norm(cross,axis=1);valid=area>1e-6;prob=np.where(valid,area,0);prob/=prob.sum();count=155000;I=rng.choice(N,count,p=prob);tr=p[I];u=rng.random(count);v=rng.random(count);flip=u+v>1;u[flip]=1-u[flip];v[flip]=1-v[flip];w=np.c_[1-u-v,u,v]
 pos=(tr*w[:,:,None]).sum(1);normal=cross[I]/area[I,None];# mesh normals are checked against local gradient direction below using source centers approximated by point offset.
 # The marching-cubes winding may face inward; outward orientation is
 # inferred from nearest source-cell vector. Use both sides only in ambiguous cases.
 from mathutils.kdtree import KDTree
 source=np.load(R/'original-corridor-third-canopy-colored-voxels-private.npz')['world'];kd=KDTree(len(source))
 for i,q in enumerate(source):kd.insert(q,i)
 kd.balance();nearest=np.empty_like(pos)
 for i,q in enumerate(pos):nearest[i]=kd.find(q)[0]
 flip=(normal*(pos-nearest)).sum(1)<0;normal[flip]*=-1;pos+=normal*rng.uniform(.025,.085,count)[:,None]
 d=rng.normal(size=(count,3));d-=normal*np.sum(d*normal,axis=1)[:,None];d/=np.linalg.norm(d,axis=1,keepdims=True).clip(1e-6);sidev=np.cross(normal,d);length=rng.uniform(.10,.24,count)[:,None];width=rng.uniform(.045,.125,count)[:,None];lift=normal*rng.uniform(.008,.023,count)[:,None]
 verts=np.stack([pos-d*length*.5,pos-d*length*.1+sidev*width*.5,pos+d*length*.5,pos-d*length*.1-sidev*width*.5,pos+lift],1).reshape(-1,3)
 a=np.arange(count)*5;faces=(a[:,None,None]+np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])[None,:,:]).reshape(-1,3)
 lin=D['color'].astype(np.float32)/255;rgb=(lin[F[I]]*w[:,:,None]).sum(1);rgb=np.clip(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*rng.uniform(1.0,2.5,count)[:,None],.001,.70)
 leaf=bpy.data.meshes.new('2004 third dense surface botanical leaf facets');leaf.from_pydata(verts.tolist(),[],faces.tolist());leaf.update();ob=bpy.data.objects.new(leaf.name,leaf);bpy.context.collection.objects.link(ob);co=leaf.color_attributes.new(name='Source leaf appearance',type='FLOAT_COLOR',domain='POINT');co.data.foreach_set('color',np.repeat(np.c_[rgb,np.ones(count)],5,axis=0).astype(np.float32).ravel())
 m=bpy.data.materials.new('2004 third physically shaded leaf surface');m.use_nodes=True;Nd,L=m.node_tree.nodes,m.node_tree.links;pr=Nd.get('Principled BSDF');pr.inputs['Roughness'].default_value=.68;at=Nd.new('ShaderNodeVertexColor');at.layer_name=co.name;L.new(at.outputs[0],pr.inputs['Base Color']);leaf.materials.append(m);bpy.context.view_layer.update()
 return dict(sourceAtlas=A,modeledOuterLeaves=count,leafTriangles=len(faces),oldSparseLeavesHidden=True,limits='Baked photo texture and physical leaf approximation; no exact unobserved plant interiors or branch survey.')
