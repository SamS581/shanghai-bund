"""Import licensed Digital Reality Lab HSRD-100 clothed adult LOD2 scans as
optional static scenic visitors. No source identities/age/metadata retained
in project; only pose source IDs for attribution. Mesh and UV unmodified
except foot origin centering; diffuse resized to 2048px and packed.
Source: https://huggingface.co/datasets/digitalrealitylab/HSRD-100
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ .
"""
import bpy,io,zipfile,json,hashlib,numpy as np,sys,os
from pathlib import Path
R=Path.cwd()/'restore/hsrd-scan-source';extended=os.environ.get('HSRD_EXTENDED')=='1';out=Path.cwd()/'restore/human-assets'/('hsrd100_lod2_extended_visitor_prototypes.blend' if extended else 'hsrd100_lod2_visitor_prototypes.blend');assert not out.exists()
# Derive texture copies on ordinary Python before this Blender invocation.
D=json.load(open(R/('verified-lod2-extended.json' if extended else 'verified-lod2.json')));assert len(D)==(22 if extended else 10)
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);audit=[]
for i,d in enumerate(D):
 f=R/Path(d['source']).name;assert f.stat().st_size==d['bytes'];assert hashlib.sha256(f.read_bytes()).hexdigest()==d['sha256'];Z=zipfile.ZipFile(f);o=next(n for n in Z.namelist()if n.lower().endswith('.obj'));txt=Z.read(o).decode().splitlines();V=[];UV=[];faces=[];loops=[]
 for l in txt:
  if l.startswith('v '):V.append([float(x)for x in l.split()[1:4]])
  elif l.startswith('vt '):UV.append([float(x)for x in l.split()[1:3]])
  elif l.startswith('f '):
   p=[x.split('/')for x in l.split()[1:]];assert len(p)==3 and all(len(x)>1 and x[1] for x in p);faces.append([int(x[0])-1 for x in p]);loops.extend([int(x[1])-1 for x in p])
 V=np.asarray(V);uv=np.asarray(UV);span=np.ptp(V,axis=0);assert 1.4<span[2]<2.1 and len(faces)<12000;V[:,:2]-=(V[:,:2].max(0)+V[:,:2].min(0))*.5;V[:,2]-=V[:,2].min();name=f'2004 CC-BY scan visitor {i:02d}';m=bpy.data.meshes.new(name);m.from_pydata(V.tolist(),[],faces);m.update();obj=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(obj);U=m.uv_layers.new(name='HSRD-100 native diffuse coordinates');U.data.foreach_set('uv',uv[loops].astype(np.float32).ravel());
 for p in m.polygons:p.use_smooth=True
 mat=bpy.data.materials.new(name+' diffuse material');mat.use_nodes=True;N,L=mat.node_tree.nodes,mat.node_tree.links;P=N.get('Principled BSDF');P.inputs['Roughness'].default_value=.78;P.inputs['Specular IOR Level'].default_value=.25;I=N.new('ShaderNodeTexImage');imagefile=R/(d['pose']+'-diffuse2048.jpg');assert imagefile.exists();I.image=bpy.data.images.load(str(imagefile),check_existing=True);I.image.pack();I.interpolation='Linear';L.new(I.outputs['Color'],P.inputs['Base Color']);m.materials.append(mat);obj['source']='Digital Reality Lab HSRD-100 CC BY 4.0';obj['sourcePose']=d['pose'];obj['license']='https://creativecommons.org/licenses/by/4.0/';obj['assetRole']='Optional static consenting adult scan; no identification or historical presence claim.';audit.append(dict(prototype=i,poseSource=d['pose'],vertices=len(V),triangles=len(faces),heightM=float(span[2]),textureSize=list(I.image.size),sourceSHA256=d['sha256']))
 print(name,len(V),len(faces),flush=True)
for obj in bpy.context.scene.objects:obj.hide_render=True
bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
(R/('visitor-library-extended-audit.json' if extended else 'visitor-library-audit.json')).write_text(json.dumps(dict(assetSource='HSRD-100 by Digital Reality Lab, CC BY 4.0',sourceURL='https://huggingface.co/datasets/digitalrealitylab/HSRD-100',licenseURL='https://creativecommons.org/licenses/by/4.0/',prototypes=audit,limits='Optional visibly human photogrammetry scans, consenting adult source subjects, no identity inferred or historic presence claimed. Static source pose and original diffuse (resized); no animation.'),indent=2));print('saved',out.stat().st_size,flush=True)
