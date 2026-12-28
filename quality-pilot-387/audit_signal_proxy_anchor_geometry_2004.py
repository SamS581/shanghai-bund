"""Private read-only anchor scan from selected physical scene; no geometry
changes or private coordinates published."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';out=[]
for o in bpy.context.scene.objects:
 name=o.name.lower()
 if o.type!='MESH' or not ('magnolia' in name or name=='solid north context 442978949' or 'luminous dial south' in name or ('178407318' in name and 'dial' in name)):continue
 V=np.array([tuple(o.matrix_world@v.co)for v in o.data.vertices]);assert len(V);out.append(dict(name=o.name,bounds=[V.min(0).tolist(),V.max(0).tolist()],topVertices=V[V[:,2]>V[:,2].max()-1.5].tolist()))
 print(o.name,len(V),'height extent',round(float(V[:,2].max()-V[:,2].min()),2),'top count',sum(V[:,2]>V[:,2].max()-1.5),flush=True)
(R/'proxy-anchor-geometry-audit-private.json').write_text(json.dumps(out,indent=2));assert out
