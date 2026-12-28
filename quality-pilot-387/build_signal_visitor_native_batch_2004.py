"""Preserve native diffuse atlas texels of one existing licensed anonymous
scanned visitor asset without changing its anatomy, placement or identity.
Only image mapping changes; existing instances of this asset stay coherent."""
import bpy,numpy as np,json,sys,subprocess,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1]

def rebuild(name,index):
 o=bpy.data.objects[name];assert o.type=='MESH'
 if o.data.users>1:o.data=o.data.copy()
 m=o.data;assert len(m.materials)==1 and m.uv_layers.active is not None;mat=m.materials[0];nodes=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE'and n.image];assert len(nodes)==1
 n=nodes[0];im=n.image;assert im.packed_file;W,H=map(int,im.size[:]);assert W>=1024 and H>=1024
 oldname=m.uv_layers.active.name;links=list(n.inputs['Vector'].links)
 if links:assert len(links)==1 and links[0].from_node.type in ('UVMAP','TEX_COORD')
 if links and links[0].from_node.type=='UVMAP':uvname=links[0].from_node.uv_map or oldname;assert uvname in m.uv_layers
 else:uvname=oldname
 uv=m.uv_layers[uvname];pix=np.array([tuple(x.uv)for x in uv.data])*np.array([W,H]);V=np.array([tuple(x.co)for x in m.vertices],dtype='<f4');L=np.array([x.vertex_index for x in m.loops],dtype='<i4');originalUV=np.array([tuple(x.uv)for x in uv.data],dtype='<f4');groups={};tiles={};skipped=0;stride=384;pad=64
 for p in m.polygons:
  ids=list(p.loop_indices);a=pix[ids];c=a.mean(0);i,j=map(int,np.floor(np.minimum(c,np.array([W,H])-1e-6)/stride));x0=max(0,i*stride-pad);y0=max(0,j*stride-pad);x1=min(W,(i+1)*stride+pad);y1=min(H,(j+1)*stride+pad)
  if x1<=x0 or y1<=y0 or np.any(a.min(0)<np.array([x0,y0])-.002)or np.any(a.max(0)>np.array([x1,y1])+.002):skipped+=1;continue
  key=(i,j);tiles[key]=[x0,y0,x1,y1];groups.setdefault(key,[]).append(p.index)
 assert sum(map(len,groups.values()))/len(m.polygons)>.8
 work=R/f'visitor-native-batch-{mode}-{index}-private';work.mkdir(exist_ok=True);(work/'source.bin').write_bytes(im.packed_file.data);(work/'bounds.json').write_text(json.dumps({f'{i}_{j}':a for (i,j),a in tiles.items()}))
 subprocess.run(['/usr/bin/python3','-c',"""from pathlib import Path
from PIL import Image
import json,sys
w=Path(sys.argv[1]);im=Image.open(w/'source.bin')
for key,(x0,y0,x1,y1) in json.loads((w/'bounds.json').read_text()).items():im.crop((x0,im.height-y1,x1,im.height-y0)).save(w/(key+'.png'))
 """,str(work)],check=True)
 new=m.uv_layers.new(name='Native existing visitor diffuse tile UV',do_init=True)
 for (i,j),faces in groups.items():
  x0,y0,x1,y1=tiles[i,j];tex=bpy.data.images.load(str(work/f'{i}_{j}.png'),check_existing=False);tex.name=f'2004 retained visitor diffuse tile {i}_{j}';tex.colorspace_settings.name=im.colorspace_settings.name;tex.alpha_mode=im.alpha_mode;tex.pack()
  nm=mat.copy();nm.name=f'2004 retained visitor diffuse {i}_{j}';t=nm.node_tree.nodes[n.name];t.image=tex;u=nm.node_tree.nodes.new('ShaderNodeUVMap');u.uv_map=new.name;nm.node_tree.links.new(u.outputs['UV'],t.inputs['Vector']);ix=len(m.materials);m.materials.append(nm)
  for fid in faces:
   p=m.polygons[fid];p.material_index=ix
   for k in p.loop_indices:new.data[k].uv=((pix[k,0]-x0)/(x1-x0),(pix[k,1]-y0)/(y1-y0))
 m.uv_layers.active=m.uv_layers[oldname];m.uv_layers[oldname].active_render=True
 assert np.array_equal(V,np.array([tuple(x.co)for x in m.vertices],dtype='<f4'))and np.array_equal(L,np.array([x.vertex_index for x in m.loops],dtype='<i4'))and np.array_equal(originalUV,np.array([tuple(x.uv)for x in m.uv_layers[uvname].data],dtype='<f4'))
 rep={'existingLicensedAsset':True,'nativeDiffuseDimensions':[W,H],'vertices':len(V),'faces':len(m.polygons),'tiledFaces':sum(map(len,groups.values())),'untouchedFaces':skipped,'tiles':len(tiles),'maxTileDimension':max(max(t[2]-t[0],t[3]-t[1])for t in tiles.values()),'retainedTilePixels':sum((t[2]-t[0])*(t[3]-t[1])for t in tiles.values()),'exactGeometryAndOriginalUVSHA256':hashlib.sha256(V.tobytes()+L.tobytes()+originalUV.tobytes()).hexdigest(),'limits':'Existing licensed source diffuse pixels preserved, no synthetic identity or geometry change. Any large/out-of-range face retains prior material.'}
 return rep

D=json.loads((R/'visitor-native-detail-selection-private.json').read_text());a=json.loads((R/'visitor-native-detail-route-views-private.json').read_text())
# Existing selected proof asset first, followed by highest projected support.
order=[D['object']]
for item in a['visibleAssets']:
 if item['object'] not in order:order.append(item['object'])
 if len(order)>=3:break
rows=[]
for i,ob in enumerate(order):
 if ob not in bpy.data.objects:raise RuntimeError('Asset absent from parallel mode')
 rows.append(rebuild(ob,i))
report={'mode':mode,'selectedExistingScans':len(rows),'originalGeometryUnchanged':True,'assets':rows,'limits':'At most three visible preexisting anonymous licensed scan assets. Source mesh and original UV exact, no new people. Selection based only on positive depth and actual ray support from five walkable viewpoints, not identity.'}
print(report,flush=True);(R/f'visitor-native-batch-{mode}-public.json').write_text(json.dumps(report,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-visitor-native-batch-2004-trial.blend'),compress=False)
