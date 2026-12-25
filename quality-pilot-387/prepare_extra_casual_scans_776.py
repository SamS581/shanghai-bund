"""Pack six more licensed HSRD-100 textured static standing models.
Use actual UV geometry and diffuse textures, metric dimensions retained;
no identity reconstruction. Assets selected by casual fall clothing and
pose, for anonymous simulation diversity."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/assets/hsrd-767/extra-776';D=json.load(open(p/'acquisition-776-public.json'));bpy.ops.wm.read_factory_settings(use_empty=True);rows=[]
for r in D['assets']:
 id=r['poseId'];root=p/id;obj=root/r['obj'];tex=root/r['previewTexture'];V=[];UV=[];F=[];L=[]
 for l in obj.open():
  if l.startswith('v '):V.append([float(x) for x in l.split()[1:4]])
  elif l.startswith('vt '):UV.append([float(x) for x in l.split()[1:3]])
  elif l.startswith('f '):
   t=[x.split('/') for x in l.split()[1:]];F.append(tuple(int(v[0])-1 for v in t));L.extend(int(v[1])-1 for v in t)
 V=np.asarray(V,'f4');mn=V.min(0);mx=V.max(0);center=(mn+mx)*.5;center[2]=mn[2];V-=center;assert 1.3<(mx-mn)[2]<2.1
 n='776 HSRD visitor '+id;me=bpy.data.meshes.new(n);me.from_pydata(V.tolist(),[],F);me.update();uv=me.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',np.asarray(UV,'f4')[np.asarray(L)].ravel());me.polygons.foreach_set('use_smooth',np.ones(len(F),'?'))
 ma=bpy.data.materials.new(n+' diffuse');ma.use_nodes=True;N=ma.node_tree.nodes;links=ma.node_tree.links;bs=N.get('Principled BSDF');bs.inputs['Roughness'].default_value=.66;bs.inputs['Specular IOR Level'].default_value=.31;im=N.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(tex),check_existing=True);im.image.pack();links.new(im.outputs['Color'],bs.inputs['Base Color']);me.materials.append(ma);o=bpy.data.objects.new(n,me);c=bpy.data.collections.new(n);c.objects.link(o);c.use_fake_user=True;rows.append({'id':id,'collection':n,'meshFaces':len(F),'heightM':float((mx-mn)[2]),'license':'CC BY 4.0'})
out=p/'extra-scans-776.blend';bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True);r={'templates':rows,'sourcePage':D['sourcePage'],'license':D['license'],'credit':D['credit'],'limits':'Consent-licensed static photogrammetry scans; intentionally anonymous synthetic visitor placements.'};(p/'templates-776-public.json').write_text(json.dumps(r,indent=2));print('776 templates',len(rows),out.stat().st_size,flush=True)
