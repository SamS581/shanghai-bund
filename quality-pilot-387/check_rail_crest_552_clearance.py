"""Compare candidate actual mesh cap clearance to the established physical
walk envelope. Conservative X clearance, not a new collision certification."""
import bpy,sys,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';e=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);o=bpy.data.objects['solid continuous rail cap'];v=np.array([list(o.matrix_world@q.co) for q in o.data.vertices]);z=-v[:,1];m=(z>=e[0,0])&(z<=e[-1,0]);gap=v[m,0]-np.interp(z[m],e[:,0],e[:,1]+e[:,3]);variant=sys.argv[sys.argv.index('--')+1];qa=p/'rail-crest-552-qa';r={'variant':variant,'capVertices':int(m.sum()),'minimumEnvelopeGapM':float(gap.min()),'p01GapM':float(np.percentile(gap,1)),'verticesBelow30CmGap':int((gap<.3).sum()),'limits':'X-axis comparison of physical rail cap and preexisting envelope; not collision certification.'};(qa/f'clearance-{variant}.json').write_text(json.dumps(r,indent=2));print(r)
