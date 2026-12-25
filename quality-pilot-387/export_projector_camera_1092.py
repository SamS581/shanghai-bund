"""Capture exact active 463 shader projection constants by SOCKET INDEX
(Blender duplicate labels otherwise overwrite defaults). No scene edits."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-projector-1090';nt=bpy.data.node_groups['403 exact source visibility north-dusk-463'];rows=[]
for n in nt.nodes:
 r={'name':n.name,'type':n.type,'operation':getattr(n,'operation',None),'inputs':[],'outputs':[]}
 for typ,ss in [('inputs',n.inputs),('outputs',n.outputs)]:
  for i,x in enumerate(ss):
   z={'i':i,'name':x.name,'linked':x.is_linked,'enabled':x.enabled}
   if hasattr(x,'default_value'):
    v=x.default_value
    if isinstance(v,(str,float,int,bool)):z['default']=v
    else:
     try:z['default']=list(v)
     except TypeError:pass
   r[typ].append(z)
 if n.type=='TEX_IMAGE' and n.image:r['image']=n.image.name
 rows.append(r)
links=[{'src':l.from_node.name,'out':list(l.from_node.outputs).index(l.from_socket),'dest':l.to_node.name,'input':list(l.to_node.inputs).index(l.to_socket)} for l in nt.links];(p/'indexed-graph-1092-private.json').write_text(json.dumps({'nodes':rows,'links':links},indent=2));print('1092 indexed graph',len(rows),len(links),flush=True)
