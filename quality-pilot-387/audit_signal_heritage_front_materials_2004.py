"""Read-only inventory of existing mapped historic façade surfaces; identify
the Asia Building source wall geometry and UVs for a license-verified
nighttime visual appearance experiment."""
import bpy,numpy as np,json
from pathlib import Path
from collections import defaultdict
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
o=bpy.data.objects['1651 Asia and Club licensed reference geometry'];m=o.data;V=np.asarray([tuple(o.matrix_world@x.co)for x in m.vertices]);groups=defaultdict(list)
for f in m.polygons:
 mat=m.materials[f.material_index];P=V[list(f.vertices)];n=np.cross(P[1]-P[0],P[2]-P[0]);n/=max(np.linalg.norm(n),1e-8)
 if f.area<.01:continue
 uv={}
 for layer in m.uv_layers:uv[layer.name]=[list(layer.data[li].uv)for li in f.loop_indices]
 groups[mat.name].append(dict(index=f.index,vertices=P.tolist(),normal=n.tolist(),area=f.area,uv=uv))
out={}
for name,rows in groups.items():
 if not rows:continue
 v=np.concatenate([q['vertices']for q in rows]);n=np.array([q['normal']for q in rows]);a=np.array([q['area']for q in rows]);mat=bpy.data.materials[name];images=[]
 for node in mat.node_tree.nodes if mat.use_nodes else []:
  if node.type=='TEX_IMAGE' and node.image:images.append(dict(name=node.image.name,dimensions=list(node.image.size)))
 out[name]=dict(count=len(rows),bounds=[v.min(0).tolist(),v.max(0).tolist()],meanNormal=np.average(n,weights=a,axis=0).tolist(),area=float(a.sum()),images=images,faces=rows if ('178410323' in name or '178410325' in name)else [])
 print(name,len(rows),'area',round(a.sum(),1),'bounds',v.min(0).round(2),v.max(0).round(2),'normal',np.average(n,weights=a,axis=0).round(2),images,flush=True)
(R/'heritage-front-material-audit-private.json').write_text(json.dumps(out,indent=2))
