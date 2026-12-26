"""Create metric reusable textured collections from new licensed casual
HSRD-100 poses. Preserve source geometry/UVs and clothing texture; no
real Bund visitor identity, no animation claimed. Same-pose paired
LOD1/LOD2 source scans allow actual close walking-height render tests.
"""
import bpy,json,numpy as np,math,time
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/assets/hsrd-1438';D=json.load(open(p/'acquisition-1441-public.json'));assert D['verifiedLOD2']>=22 and D['verifiedLOD1']>=4
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.context.preferences.filepaths.save_version=0
rows=[];centers={};clothing=p/'clothing-1445/clothing-1445-public.json';variants={(q['poseId'],q['lod']):q for q in json.load(open(clothing))['rows']} if clothing.exists() else {}
for r in D['assets']:
 q=p/'mesh-1441'/r['path'];f=q/'mesh.obj';tex=q/'diffuse.jpg';id=r['poseId'];lod=r['lod'];V=[];UV=[];F=[];L=[]
 for line in f.open():
  if line.startswith('v '):V.append([float(x) for x in line.split()[1:4]])
  elif line.startswith('vt '):UV.append([float(x) for x in line.split()[1:3]])
  elif line.startswith('f '):
   t=[x.split('/') for x in line.split()[1:]];idx=[int(x[0]) for x in t];uv=[int(x[1]) for x in t];F.append(tuple(j-1 if j>0 else len(V)+j for j in idx));L.extend(j-1 if j>0 else len(UV)+j for j in uv)
 V=np.asarray(V,'f4');mn=V.min(0);mx=V.max(0);assert 1.3<(mx-mn)[2]<2.3,(id,lod,mn,mx);center=(mn+mx)*.5;center[2]=mn[2];V-=center
 name='1443 HSRD '+id+' '+lod.upper();mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],F);mesh.update();assert len(UV)>0 and len(L)==len(mesh.loops),(id,lod,len(UV),len(L),len(mesh.loops));uv=mesh.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',np.asarray(UV,'f4')[np.asarray(L)].ravel());mesh.polygons.foreach_set('use_smooth',np.ones(len(F),'?'))
 ma=bpy.data.materials.new(name+' physical clothing');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF');b.inputs['Roughness'].default_value=.65;b.inputs['Specular IOR Level'].default_value=.32;tn=n.new('ShaderNodeTexImage');tn.image=bpy.data.images.load(str(tex),check_existing=True);tn.image.pack();l.new(tn.outputs['Color'],b.inputs['Base Color']);mesh.materials.append(ma)
 ob=bpy.data.objects.new(name,mesh);co=bpy.data.collections.new(name);co.objects.link(ob);co.use_fake_user=True
 rows.append({'poseId':id,'activity':r['activity'],'lod':lod,'variant':'original','collection':co.name,'vertexCount':len(V),'faceCount':len(F),'originalDimensionsM':(mx-mn).tolist(),'sourceHeightM':r['heightM'],'textureResolution':list(tn.image.size),'source':D['sourcePage'],'license':D['license']});centers[id,lod]=center.tolist();print('1443',name,len(V),len(F),flush=True)
 # Neutral clothing derivatives remain optional until actual render review.
 vr=variants.get((id,lod))
 if vr:
  variant=ma.copy();variant.name=name+' neutral clothing';node=next(n for n in variant.node_tree.nodes if n.type=='TEX_IMAGE');node.image=bpy.data.images.load(str(p/'clothing-1445'/vr['textureFile']),check_existing=True);node.image.pack()
  vv=ob.copy();vv.name=name+' neutral';vv.material_slots[0].link='OBJECT';vv.material_slots[0].material=variant;cc=bpy.data.collections.new(vv.name);cc.objects.link(vv);cc.use_fake_user=True
  rows.append(dict(rows[-1],variant='neutral',collection=cc.name,sourceTextureDerivative=vr['derivedTextureSHA256']))
# Verify matched source pose dimensional consistency between LODs.
by={(q['poseId'],q['lod']):q for q in rows if q['variant']=='original'};pairs=[];incompatible=[]
for q in rows:
 if q['lod']!='lod1' or q['variant']!='original':continue
 a=by.get((q['poseId'],'lod2'))
 if not a:continue
 diff=np.asarray(q['originalDimensionsM'])-np.asarray(a['originalDimensionsM']);
 if abs(diff).max()>=.06:incompatible.append({'poseId':q['poseId'],'dimensionDeltaM':diff.tolist()});continue
 pairs.append({'poseId':q['poseId'],'dimensionDeltaM':diff.tolist(),'vertexRatio':q['vertexCount']/a['vertexCount'],'faceRatio':q['faceCount']/a['faceCount']})
rep={'sourcePage':D['sourcePage'],'license':D['license'],'credit':D['credit'],'templates':rows,'pairedLODValidation':pairs,'incompatibleLODs':incompatible,'uniqueNewPoseIds':len({q['poseId'] for q in rows}),'limits':'Reusable static photogrammetry templates, no additional captured individuals (same ten source scan subjects), floor-aligned metric geometry and actual UV texture. No scene integration yet.'};(p/'template-1443-public.json').write_text(json.dumps(rep,indent=2));out=p/'activity-templates-1443-private.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True);print('1443 template pack verified',len(rows),out.stat().st_size,flush=True)
