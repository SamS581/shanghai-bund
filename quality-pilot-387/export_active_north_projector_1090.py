"""Inspect exact nested active 463 source graph and packed source/depth/ID
images. Prior viewport raycast hit hidden render-only legacy proxy; distinguish
actual render enable state. Private diagnostic, no material or geometry changes."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-projector-1090';p.mkdir(exist_ok=True);groups={};images={}
def scan(nt):
 if nt.name in groups:return
 rows=[];groups[nt.name]={'nodes':rows,'links':[]}
 for node in nt.nodes:
  row={'name':node.name,'type':node.type,'inputs':{}}
  for i in node.inputs:
   if i.is_linked or not hasattr(i,'default_value'):continue
   v=i.default_value
   if isinstance(v,(str,float,int,bool)):row['inputs'][i.name]=v
   else:
    try:row['inputs'][i.name]=list(v)
    except TypeError:pass
  if node.type=='GROUP' and node.node_tree:row['group']=node.node_tree.name;scan(node.node_tree)
  if node.type=='TEX_IMAGE' and node.image:
   im=node.image;row.update({'image':im.name,'size':list(im.size),'extension':node.extension,'interpolation':node.interpolation})
   if im.name.startswith('north-city-') and im.packed_file and im.name not in images:
    f=p/(im.name.replace('/','_')+'-private.bin');f.write_bytes(bytes(im.packed_file.data));images[im.name]={'file':f.name,'size':f.stat().st_size,'dimensions':list(im.size),'format':im.file_format,'colorSpace':im.colorspace_settings.name}
  rows.append(row)
 groups[nt.name]['links']=[{'src':l.from_node.name,'out':l.from_socket.name,'dest':l.to_node.name,'input':l.to_socket.name} for l in nt.links]
for m in bpy.data.materials:
 if m.use_nodes and m.node_tree.nodes.get('Northern observed dusk toggle 463'):scan(m.node_tree)
for im in bpy.data.images:
 if im.name.startswith('north-city-') and im.packed_file and im.name not in images:
  f=p/(im.name.replace('/','_')+'-private.bin');f.write_bytes(bytes(im.packed_file.data));images[im.name]={'file':f.name,'size':f.stat().st_size,'dimensions':list(im.size),'format':im.file_format,'colorSpace':im.colorspace_settings.name}
(p/'active-graph-1090-private.json').write_text(json.dumps({'groups':groups,'images':images,'limits':'Exact nested material groups and packed source images. Export only, no rendering state changes.'},indent=2));print('1090 nested groups and packed source images',len(groups),len(images),flush=True)
