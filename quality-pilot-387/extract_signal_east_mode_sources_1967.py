"""Recover only relevant packed calibrated mode source images and projection
node metadata from user's existing authorized scene. Keep all image derivatives
private. Do not write to scene or export other assets."""
import bpy,json,sys,re
from pathlib import Path
mode=sys.argv[-1];J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';folder=O/f'mode-{mode}-sources-private';folder.mkdir(exist_ok=True)
gname='1706 actual multi-anchor day facade source' if mode=='day' else '1695 actual multi-anchor night facade source'
g=bpy.data.node_groups.get(gname);assert g
visited=set();report={};images={}
def value(v):
 if isinstance(v,(int,float,str,bool)):return v
 try:return list(v)
 except:return repr(v)
def audit(tree):
 if tree.name in visited:return
 visited.add(tree.name);nodes=[]
 for n in tree.nodes:
  q={'name':n.name,'type':n.type,'label':n.label}
  if hasattr(n,'operation'):q['operation']=n.operation
  if n.type=='GROUP' and n.node_tree:q['group']=n.node_tree.name;audit(n.node_tree)
  if n.type=='TEX_IMAGE' and n.image:
   im=n.image;q['image']=im.name
   if im.name not in images:
    # original packed bytes, no render transform
    if im.packed_file:
     nm=re.sub(r'[^A-Za-z0-9_.-]','_',im.name);path=folder/nm
     path.write_bytes(im.packed_file.data);images[im.name]={'filename':nm,'size':list(im.size),'colorspace':im.colorspace_settings.name,'bytes':path.stat().st_size}
    else:images[im.name]={'size':list(im.size),'packed':False}
  q['inputs']=[]
  for i,inp in enumerate(n.inputs):
   if inp.is_linked: q['inputs'].append({'idx':i,'name':inp.name,'linkFrom':[(l.from_node.name,l.from_socket.name)for l in inp.links]})
   elif hasattr(inp,'default_value'):q['inputs'].append({'idx':i,'name':inp.name,'value':value(inp.default_value)})
  nodes.append(q)
 report[tree.name]=nodes
audit(g)
(O/f'east-{mode}-source-projection-graph-private.json').write_text(json.dumps({'group':gname,'images':images,'nodes':report},indent=2))
print('groups',list(report),'images',[(k,v.get('size'),v.get('bytes'))for k,v in images.items()])
