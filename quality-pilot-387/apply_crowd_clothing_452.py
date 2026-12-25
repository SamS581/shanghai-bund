"""Shared material and mesh variants. No duplicated crowd positions;
selection is seeded and independent of viewer."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'people-445-mint/clothes-452';rows=json.load(open(d/'manifest.json'))['variants'];rng=np.random.default_rng(452);variants={}
for r in rows:
 s=r['sourceSlug'];C=bpy.data.collections['CC0 crowd template '+s];N=bpy.data.collections.new('CC0 apparel variant '+s+' '+str(r['variant']))
 for o in C.objects:
  me=o.data.copy();a=bpy.data.objects.new('CC0 apparel '+s,me);N.objects.link(a)
  for j,ma in enumerate(me.materials):
   mm=ma.copy();bs=mm.node_tree.nodes.get('Principled BSDF');socket=bs.inputs['Base Color'];assert socket.is_linked
   n=socket.links[0].from_node;assert n.type=='TEX_IMAGE',n.type
   n.image=bpy.data.images.load(str(Path.cwd()/r['file']),check_existing=True);me.materials[j]=mm
 variants.setdefault(s,[]).append(N)
counts={}
for o in bpy.data.objects:
 if not o.name.startswith('crowd CC0 ') or not o.instance_collection:continue
 slug=o.instance_collection.name.replace('CC0 crowd template ','')
 if slug not in variants:continue
 ks=variants[slug];i=int(rng.integers(-1,len(ks)))
 if i>=0:o.instance_collection=ks[i]
 n=o.instance_collection.name;counts[n]=counts.get(n,0)+1
report={'variants':len(rows),'instanceCounts':counts,'limits':'CC0 synthetic clothing color derivatives selected at fixed geometry positions. Repeated pose geometry remains. No claims of exact actual people.'};(d/'applied-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-452-diverse-candidate.blend'))
