"""One physical, source-supported probable Shanghai Bund CITIC Plaza tower:
official 228m height and public mapped site, roof fit from 12 training views,
8 reserved checks. No architect imagery as texture. Unseen lower metal/glass
treatment and floor bands are explicitly inferred, no exact architectural
survey or verified interior."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode='dusk'):
 q=json.load(open(R/'western-citic-textured-private.json'));P=np.array(q['baseWithoutClosingVertex']);n=len(P);h=q['height'];base=q['baseHeight'];name='2004 source-fitted probable Shanghai Bund CITIC Plaza'
 assert name not in bpy.data.objects;V=np.r_[np.c_[P,np.full(n,base)],np.c_[P,np.full(n,h)]];F=[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]
 pts=[Vector((x,y,0.))for x,y in P];tris=tessellate_polygon([pts]);coords=np.array([tuple(v)for v in pts]);T=[tuple(int(v) if isinstance(v,int)else int(np.argmin(np.linalg.norm(coords-np.array(tuple(v)),axis=1)))for v in f)for f in tris];F += [tuple(k+n for k in f)for f in T]+[tuple(reversed(f))for f in T]
 a,b,c=V[list(F[0])[:3]]
 if np.dot(np.cross(b-a,c-a),a[:]-np.r_[P.mean(0),a[2]])<0:F=[tuple(reversed(f))for f in F]
 m=bpy.data.meshes.new(name);m.from_pydata(V.tolist(),[],F);m.update();o=bpy.data.objects.new(name,m);bpy.context.scene.collection.objects.link(o)
 uv=m.uv_layers.new(name='physical footprint facade UV')
 for i in range(n):
  face=m.polygons[i]
  for li in face.loop_indices:
   k=m.loops[li].vertex_index;j=k%n;x=(i+1)/n if j==(i+1)%n else i/n;uv.data[li].uv=(x,float(k>=n))
 mat=bpy.data.materials.new(name+' observed facade '+mode);mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.48;p.inputs['Metallic'].default_value=.16
 if mode=='night':
  p.inputs['Base Color'].default_value=(.025,.032,.042,1);p.inputs['Emission Color'].default_value=(.12,.15,.19,1);p.inputs['Emission Strength'].default_value=.045
 else:
  T=N.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(R/q['textureAudit']['file']),check_existing=True);T.image.pack()
  M=N.new('ShaderNodeTexImage');M.image=bpy.data.images.load(str(R/q['textureAudit']['maskFile']),check_existing=True);M.image.colorspace_settings.name='Non-Color';M.image.pack()
  U=N.new('ShaderNodeUVMap');U.uv_map=uv.name
  for t in (T,M):L.new(U.outputs['UV'],t.inputs['Vector'])
  # Subtle inferred glass-floor banding only on unobserved facades,
  # preserving the actual source texture wherever corroborated.
  xyz=N.new('ShaderNodeSeparateXYZ');L.new(U.outputs['UV'],xyz.inputs[0]);f=N.new('ShaderNodeMath');f.operation='MULTIPLY';f.inputs[1].default_value=(h-base)/4.5;L.new(xyz.outputs['Y'],f.inputs[0]);fract=N.new('ShaderNodeMath');fract.operation='FRACT';L.new(f.outputs[0],fract.inputs[0]);band=N.new('ShaderNodeMath');band.operation='LESS_THAN';band.inputs[1].default_value=.085;L.new(fract.outputs[0],band.inputs[0]);mix=N.new('ShaderNodeMixRGB');L.new(band.outputs[0],mix.inputs[0]);col=np.asarray(q['textureAudit']['fallbackColor']);lin=np.where(col<=.04045,col/12.92,((col+.055)/1.055)**2.4);mix.inputs[1].default_value=(*lin,1);mix.inputs[2].default_value=(*(.78*lin),1)
  select=N.new('ShaderNodeMixRGB');L.new(M.outputs['Color'],select.inputs[0]);L.new(mix.outputs['Color'],select.inputs[1]);L.new(T.outputs['Color'],select.inputs[2]);L.new(select.outputs[0],p.inputs['Base Color'])
  if mode=='dusk':L.new(select.outputs[0],p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=.12
  else:
   sat=N.new('ShaderNodeHueSaturation');sat.inputs['Saturation'].default_value=.7;sat.inputs['Value'].default_value=.88;L.new(select.outputs[0],sat.inputs['Color']);L.new(sat.outputs['Color'],p.inputs['Base Color'])
 roof=bpy.data.materials.new(name+' inferred rooftop');roof.use_nodes=True;pp=roof.node_tree.nodes.get('Principled BSDF');pp.inputs['Base Color'].default_value=(.11,.14,.17,1);pp.inputs['Roughness'].default_value=.68;m.materials.append(mat);m.materials.append(roof)
 for f in m.polygons[n:]:f.material_index=1
 return dict(publicOSMWay=q['publicOSMWay'],height=h,faces=len(F),sourceSupportedTexels=q['textureAudit']['supportedTexels'],limits='Approximate upper tower outline and unseen glass floor treatment; no neighboring stepped structure claimed.')
