"""Compare built rail meshes, curb and wires to the conservative physical
walk envelope. No claim of interactive collision certification."""
import bpy,json,sys,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);variant=sys.argv[sys.argv.index('--')+1];rows=[]
for label,prefix in [('cap','solid continuous rail cap'),('posts','leaning steel post'),('wires','steel tension wire'),('curb','continuous photo-guided stone river rail curb')]:
 vs=[]
 for o in bpy.data.objects:
  if o.type=='MESH' and o.name.startswith(prefix):
   a=np.array([list(o.matrix_world@v.co) for v in o.data.vertices]);z=-a[:,1];keep=(z>=E[0,0])&(z<=E[-1,0]);vs.extend((a[keep,0]-np.interp(z[keep],E[:,0],E[:,1]+E[:,3])).tolist())
 if not vs:continue
 a=np.asarray(vs);rows.append({'component':label,'vertices':len(a),'minimumGapM':float(a.min()),'p01GapM':float(np.percentile(a,1)),'below30Cm':int((a<.3).sum()),'insideEnvelope':int((a<0).sum())})
r={'variant':variant,'components':rows,'limits':'Conservative X-axis clearance to walk envelope, not collision certified.'};(p/f'rail-profile-560-clearance-{variant}.json').write_text(json.dumps(r,indent=2));print(r)
