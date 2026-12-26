"""Compose isolated local render snapshots; does not edit old assets."""
import numpy as np,json
from pathlib import Path
P=Path(__file__).resolve().parent;c=np.load(P/'shuttle-cabin-mesh.npz')
def combine(kind,openfrac):
 a=np.load(P.parent/'shanghai-118f-fixture-materials-candidate'/f'{kind}-local-module.npz')
 names=a['group_names'][a['group_ids']];keep=~np.isin(names,['bounded-cabin','cabin-ceiling-display'])
 if kind=='119f':keep&=~((names=='doors')&(np.abs(a['vertices'][a['triangles']][:,:,0]).max(axis=1)<.57))
 verts=c['vertices'].copy();F=c['triangles'];G=c['group_ids'];cn=c['group_names'];cg=cn[G]
 for grp,sig in [('landing-door-L',-1),('landing-door-R',1),('cabin-door-L',-1),('cabin-door-R',1)]:
  ii=np.unique(F[cg==grp]);verts[ii,0]+=sig*.55*openfrac
 # Entire old hall vertex array is safe (some unused after face filter), material IDs offset to avoid collision.
 name=f'{kind}-{"open" if openfrac else "closed"}-combined.npz'
 np.savez_compressed(P/name,vertices=np.concatenate([verts,a['vertices']]),triangles=np.concatenate([F,a['triangles'][keep]+len(verts)]),material_ids=np.r_[c['material_ids'],a['material_ids'][keep]+100],group_ids=np.r_[G,a['group_ids'][keep]+len(cn)],group_names=np.r_[cn,np.char.add('hall-',a['group_names'])],vertex_uv=np.concatenate([c['vertex_uv'],a['vertex_uv']]))
 return name
result=[combine(k,o) for k in ['b2','119f'] for o in [0,1]]
views=[
 {'name':'B2-hall-portal','camera':[0,1.65,4.65],'target':[0,1.36,-.82],'hfovDeg':79,'snapshot':'b2-open-combined.npz'},
 {'name':'B2-threshold-close','camera':[.01,1.65,.75],'target':[0,1.32,-1.80],'hfovDeg':80,'snapshot':'b2-open-combined.npz'},
 {'name':'cabin-ceiling-monitor-upward','camera':[-.48,1.57,-1.95],'target':[.62,2.36,-.55],'hfovDeg':88,'snapshot':'b2-closed-combined.npz'},
 {'name':'cabin-closed-looking-front','camera':[0,1.65,-1.76],'target':[0,1.33,-.16],'hfovDeg':88,'snapshot':'b2-closed-combined.npz'},
 {'name':'cabin-closed-looking-rear','camera':[0,1.65,-.28],'target':[0,1.40,-2.20],'hfovDeg':85,'snapshot':'b2-closed-combined.npz'},
 {'name':'119F-exit-example','camera':[0,1.65,-1.35],'target':[0,1.43,2.1],'hfovDeg':76,'snapshot':'119f-open-combined.npz'},
]
for v in views:
 d=np.array(v['target'])-v['camera'];v['forwardWorld']=(d/np.linalg.norm(d)).tolist()
(P/'visual-snapshot-public.json').write_text(json.dumps({'snapshots':result,'materialMapping':'Cabin IDs unchanged; combined hall IDs are prior hall IDs +100. Load previous material set from ../shanghai-118f-fixture-materials-candidate/materials-public.json and prefix IDs. Cabin PBR map paths from this directory; hall maps from prior. Coordinates local x east,y up,z south; Blender x,-z,y.',
'views':views,'illumination':'Use ray-traced reflections, actual blue emissive ceiling content and small warm ceiling spots. Source imagery indicates warm pinspots plus cool moving ceiling lights. Candidate 10 tiny downward fixtures 3000K, starting 4–7 W each in Blender; display screen 1.65 emission as candidate, not measured luminance. B2 hall cool bright lights and turquoise panels, upstairs example more subdued neutral.',
'critical':'B2 and historical 119F hall comparison only. Do not place at any global 118F doorway without registration. All scene geometry static other than visual door-group translations.'},indent=2))
