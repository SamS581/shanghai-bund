"""Remove only the audited unsupported 10-face proxy occupying open promenade.
Public map: OSM contributors, ODbL 1.0, local bbox survey 2026-12-28.
Independent 2026 licensed source: Wikimedia Commons DvTor8303, CC0,
https://commons.wikimedia.org/wiki/File:Shanghai_Bund_at_night_20260417_(1).jpg
The exact proxy face signatures are taken from the existing geometry audit,
not inferred from color alone. No other context geometry is changed."""
import bpy,bmesh,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 record=json.load(open(R/'north-context-visible-actors-audit-private.json'))['objects']['1651 mapped city proxy context'];V=np.asarray(record['vertices']);oldFaces=record['faces'];o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;W=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices])
 def sig(p):return tuple(sorted(tuple(v)for v in np.round(p,4)))
 selected={sig(V[oldFaces[i]])for i in range(24351,24361)};assert len(selected)==10
 hits=[f.index for f in m.polygons if sig(W[list(f.vertices)])in selected];assert len(hits)==10,(len(hits),hits)
 # Verify the selected signatures form exactly one bounded small structure.
 before=len(m.polygons);points=np.concatenate([W[list(m.polygons[i].vertices)]for i in hits]);extent=points.max(0)-points.min(0);assert np.all(extent>3) and np.all(extent<16)
 bm=bmesh.new();bm.from_mesh(m);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in hits],context='FACES');bm.to_mesh(m);bm.free();m.update();assert before-len(m.polygons)==10
 return dict(removedFaces=10,priorFaces=before,remainingFaces=len(m.polygons),extentM=extent.tolist(),limits='One proxy component in open promenade, absent from 2014 and 2026 photographs and current map building records; no removal of mapped historic geometry.')
