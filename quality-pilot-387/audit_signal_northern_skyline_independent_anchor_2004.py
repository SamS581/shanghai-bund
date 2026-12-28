"""Read selected physical Magnolia roof, to calibrate a separate skyline
landmark without borrowing target tower fit or altering selected scene."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';o=bpy.data.objects['solid north context 442978949'];m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);top=V[V[:,2]>V[:,2].max()-2];assert len(top)>=2 and V[:,2].max()-V[:,2].min()>300
(R/'northern-skyline-independent-magnolia-roof-private.json').write_text(json.dumps(dict(object=o.name,roof=top.tolist(),vertices=len(V),faces=len(m.polygons),minHeight=float(V[:,2].min()),maxHeight=float(V[:,2].max()))));print('independent selected roof vertices',len(top),'height',V[:,2].max()-V[:,2].min())
