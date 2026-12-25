"""Extract active 472 daytime source graph by socket index and six packed
training RGB alpha/depth/id images for source-only visibility correction.
No scene edits or private owner photos exported; source images remain private."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104';p.mkdir(exist_ok=True);nt=bpy.data.node_groups['403 exact source visibility north-day-472'];rows=[];images={}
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
 if n.type=='TEX_IMAGE' and n.image:
  im=n.image;r['image']=im.name
  if im.name.startswith('north-day-') and im.packed_file and im.name not in images:
   f=p/(im.name+'-private.bin');f.write_bytes(bytes(im.packed_file.data));images[im.name]={'file':f.name,'size':f.stat().st_size,'dimensions':list(im.size),'colorSpace':im.colorspace_settings.name}
 rows.append(r)
links=[{'src':l.from_node.name,'out':list(l.from_node.outputs).index(l.from_socket),'dest':l.to_node.name,'input':list(l.to_node.inputs).index(l.to_socket)} for l in nt.links];(p/'indexed-graph-1104-private.json').write_text(json.dumps({'nodes':rows,'links':links,'images':images,'limits':'Exact active public day training projector source images; no edits or holdout data.'},indent=2));print('1104 exact north day indexed source graph',len(rows),len(images),flush=True)
