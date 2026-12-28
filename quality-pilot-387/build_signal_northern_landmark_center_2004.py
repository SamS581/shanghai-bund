"""Public mapped footprint + photo-constrained upper building trial.
No removal of generic prior proxy until explicit component audit.
Dusk source appearance; inferred back/lower facade, no surveyed building claim.
© OpenStreetMap contributors ODbL 1.0; source imagery original attribution."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode='dusk',ids=None):
 Q=json.load(open(R/'northern-landmark-center-textured-private.json'));out=[]
 for q in Q:
  id=q['publicOSMWay']
  if ids is not None and id not in ids:continue
  name=f'2004 inferred Shanghai Landmark Center {q['target']} upper mass'
  assert not any(name==o.name and not o.hide_render for o in bpy.context.scene.objects),('duplicate existing mapped actor',id)
  P=np.array(q['baseWithoutClosingVertex']);n=len(P);baseZ=float(q.get('baseHeight',-3.4));V=np.r_[np.c_[P,np.full(n,baseZ)],np.c_[P,np.full(n,q['height'])]];F=[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]
  pts=[Vector((x,y,0.))for x,y in P];tris=tessellate_polygon([pts]);coords=np.array([tuple(v)for v in pts]);T=[tuple(int(v)if isinstance(v,int)else int(np.argmin(np.linalg.norm(coords-np.array(tuple(v)),axis=1)))for v in f)for f in tris];F += [tuple(k+n for k in f)for f in T]+[tuple(reversed(f))for f in T]
  a,b,c=V[list(F[0])[:3]]
  if np.dot(np.cross(b-a,c-a),a[:]-np.r_[P.mean(0),a[2]])<0:F=[tuple(reversed(f))for f in F]
  m=bpy.data.meshes.new(name);m.from_pydata(V.tolist(),[],F);m.update();o=bpy.data.objects.new(name,m);bpy.context.scene.collection.objects.link(o)
  uv=m.uv_layers.new(name='physical footprint facade UV')
  for i in range(n):
   face=m.polygons[i]
   for li in face.loop_indices:
    k=m.loops[li].vertex_index;j=k%n;x=(i+1)/n if j==(i+1)%n else i/n;uv.data[li].uv=(x,1. if k>=n else (baseZ+3.4)/(q['height']+3.4))
  mat=bpy.data.materials.new(name+' facade '+mode);mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.55;p.inputs['Metallic'].default_value=.10
  if mode=='night':
   p.inputs['Base Color'].default_value=(.025,.032,.042,1);p.inputs['Emission Color'].default_value=(.12,.15,.19,1);p.inputs['Emission Strength'].default_value=.045
  else:
   im=bpy.data.images.load(str(R/q['textureAudit']['file']),check_existing=True);im.pack();T=N.new('ShaderNodeTexImage');T.image=im;U=N.new('ShaderNodeUVMap');U.uv_map=uv.name;L.new(U.outputs['UV'],T.inputs['Vector']);L.new(T.outputs['Color'],p.inputs['Base Color'])
   if mode=='dusk':L.new(T.outputs['Color'],p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=.15
   else:
    sat=N.new('ShaderNodeHueSaturation');sat.inputs['Saturation'].default_value=.65;sat.inputs['Value'].default_value=.85;L.new(T.outputs['Color'],sat.inputs['Color']);L.new(sat.outputs['Color'],p.inputs['Base Color'])
  roof=bpy.data.materials.new(name+' inferred roof');roof.use_nodes=True;p=roof.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.14,.17,.19,1);p.inputs['Roughness'].default_value=.7;m.materials.append(mat);m.materials.append(roof)
  for face in m.polygons[n:]:face.material_index=1
  out.append(dict(id=id,target=q['target'],height=q['height'],baseHeight=baseZ,faces=len(F),sourceSupportedTexels=q['textureAudit']['supportedTexels']))
 print(json.dumps(out),flush=True);return out
