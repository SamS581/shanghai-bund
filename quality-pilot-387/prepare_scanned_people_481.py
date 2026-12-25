"""Import authorized HSRD-100 CC BY 4.0 textured scans into reusable metric
static entourage templates. No body identity inference; scene placements are
anonymous simulation. Source mesh has ~10k faces, 4K diffuse. 2K textures for
CPU preview, original preserved for final quality."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'assets/hsrd-481';D=json.load(open(d/'acquisition-report.json'));rows=[]
# The canonical file is generated in a clean scene, no actual Bund geometry.
bpy.ops.wm.read_factory_settings(use_empty=True)
for r in D['assets']:
 id=r['poseId'];root=d/id;f=next(root.glob('*.obj'));tex=next(root.glob('*_diffuse-preview2k.jpg'));V=[];UV=[];F=[];L=[]
 for l in f.open():
  if l.startswith('v '):V.append([float(x) for x in l.split()[1:4]])
  elif l.startswith('vt '):UV.append([float(x) for x in l.split()[1:3]])
  elif l.startswith('f '):
   t=[x.split('/') for x in l.split()[1:]];F.append(tuple(int(v[0])-1 for v in t));L.extend(int(v[1])-1 for v in t)
 V=np.asarray(V,'f4');mn=V.min(0);mx=V.max(0);center=(mn+mx)*.5;center[2]=mn[2];V-=center
 name='HSRD scanned visitor '+id;me=bpy.data.meshes.new(name);me.from_pydata(V.tolist(),[],F);me.update();uv=me.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',np.asarray(UV,'f4')[np.asarray(L)].ravel());me.polygons.foreach_set('use_smooth',np.ones(len(F),'?'))
 ma=bpy.data.materials.new(name+' diffuse');ma.use_nodes=True;nodes=ma.node_tree.nodes;links=ma.node_tree.links;bs=nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.65;bs.inputs['Specular IOR Level'].default_value=.32
 tn=nodes.new('ShaderNodeTexImage');tn.image=bpy.data.images.load(str(tex),check_existing=True);tn.image.pack();links.new(tn.outputs['Color'],bs.inputs['Base Color']);me.materials.append(ma)
 obj=bpy.data.objects.new(name,me);co=bpy.data.collections.new(name);co.objects.link(obj);co.use_fake_user=True
 rows.append({'id':id,'collection':co.name,'meshFaces':len(F),'originalDimensionsM':(mx-mn).tolist(),'previewTexture':[2048,2048],'source':'Digital Reality Lab HSRD-100 CC BY4.0'})
bpy.context.preferences.filepaths.save_version=0;out=p/'hsrd-481-templates-private.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True);rep={'templates':rows,'license':D['license'],'sourcePage':D['sourcePage'],'credit':D['credit'],'limits':'Static consented scans, anonymous modeled visitor positions; source lighting partly baked into diffuse texture.'};(p/'hsrd-481-template-report.json').write_text(json.dumps(rep,indent=2));print('created',len(rows),out.stat().st_size,flush=True)
