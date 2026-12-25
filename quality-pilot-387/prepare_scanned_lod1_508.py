"""Build higher-detail, linked static HSRD-100 scan templates.
Native 100k-face LOD1 meshes, 8K source textures reduced to 4K for CPU preview.
All poses coincide with existing anonymous scan replacements."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'assets/hsrd-507-lod1';D=json.load(open(d/'report.json'));old=json.load(open(p/'hsrd-481-template-report.json'))
bpy.ops.wm.read_factory_settings(use_empty=True);rows=[]
for r in D['assets']:
 id=r['poseId'];root=d/id;f=next(root.glob('*.obj'));tex=next(root.glob('*-preview4k.jpg'));V=[];UV=[];F=[];L=[]
 for line in f.open():
  if line.startswith('v '):V.append([float(x) for x in line.split()[1:4]])
  elif line.startswith('vt '):UV.append([float(x) for x in line.split()[1:3]])
  elif line.startswith('f '):
   t=[x.split('/') for x in line.split()[1:]];F.append(tuple(int(v[0])-1 for v in t));L.extend(int(v[1])-1 for v in t)
 V=np.asarray(V,'f4');mn=V.min(0);mx=V.max(0);center=(mn+mx)*.5;center[2]=mn[2];V-=center
 prev=next(q for q in old['templates'] if q['id']==id);delta=np.abs(mx-mn-np.array(prev['originalDimensionsM']));assert delta.max()<.06,(id,delta)
 name='HSRD LOD1 visitor '+id;mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],F);mesh.update();uv=mesh.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',np.asarray(UV,'f4')[np.asarray(L)].ravel());mesh.polygons.foreach_set('use_smooth',np.ones(len(F),'?'))
 ma=bpy.data.materials.new(name+' diffuse');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.65;bs.inputs['Specular IOR Level'].default_value=.32
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(tex),check_existing=True);t.image.pack();l.new(t.outputs['Color'],bs.inputs['Base Color']);mesh.materials.append(ma)
 o=bpy.data.objects.new(name,mesh);co=bpy.data.collections.new(name);co.objects.link(o);co.use_fake_user=True
 rows.append({'id':id,'collection':co.name,'meshFaces':len(F),'previousFaces':prev['meshFaces'],'previewTexture':[4096,4096],'sourceTexture':[8192,8192],'originalDimensionsM':(mx-mn).tolist(),'maxDimensionChangeM':float(delta.max())});print(rows[-1],flush=True)
out=p/'hsrd-508-lod1-templates-private.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True);(p/'hsrd-508-lod1-template-report.json').write_text(json.dumps({'templates':rows,'license':'CC BY 4.0','credit':D['credit'],'limits':'Higher detail static scans, no animation or identity reconstruction.'},indent=2))
