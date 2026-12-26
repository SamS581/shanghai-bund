"""Select the verified current north-day visibility+geometry correction
after 1316 actual source and eye-height tests. Runtime guard checks that
the new selection changes only day geometry and day projector constants.
Original scene file unchanged; reversible candidate callback."""
import bpy,json,hashlib,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';root=p/'north-context-1016';d=p/'north-clean-1316-actual';r=json.load(open(d/'evaluation-1316-public.json'));valid=[q for q in r['rows'] if not q.get('walkingEye')];assert len(valid)==2 and all(q['relativeImprovementPct']>0 for q in valid)
G=json.load(open(root/'joint-bank-1091/geometry-1091-private.json'));projector=bpy.data.node_groups['403 exact source visibility north-day-472'];prev=bpy.app.driver_namespace['apply_selected_923'];objects=[bpy.data.objects[q['object']] for q in G.values()]
def record(m,flag):
 os.environ['BUND_DAY_NORTH_CLEAN']=flag;prev(m);a={}
 for ob in objects:
  x=np.array([list(v.co) for v in ob.data.vertices],dtype='f4');a[ob.name]=hashlib.sha256(x.tobytes()).hexdigest()
 tex={n.name:n.image.name for n in projector.nodes if n.type=='TEX_IMAGE' and n.image}
 vec={}
 for n in projector.nodes:
  if n.type!='VECT_MATH' or n.operation not in ('SUBTRACT','DOT_PRODUCT'):continue
  for i,x in enumerate(n.inputs):
   if x.is_linked:continue
   try:vec[n.name+str(i)]=list(x.default_value)
   except (TypeError,AttributeError):pass
 return a,tex,vec
checks=[]
for m in ['day','dusk','night']:
 a,b,c=record(m,'0');A,B,C=record(m,'1');row={'mode':m,'geometryObjectsChanged':sum(a[k]!=A[k] for k in a),'projectorTextureBindingsChanged':sum(b[k]!=B[k] for k in b),'projectorVectorConstantsChanged':sum(c[k]!=C[k] for k in c)};checks.append(row)
 if m=='day':assert row['geometryObjectsChanged']>0 and row['projectorTextureBindingsChanged']==18,row
 else:assert a==A and b==B and c==C,row
def selected(m):
 os.environ['BUND_DAY_NORTH_CLEAN']='1' if m=='day' else '0';prev(m)
bpy.app.driver_namespace['apply_selected_923']=selected
selected('day')
(d/'selected-1327-public.json').write_text(json.dumps({'selection':'current verified north day geometry + corrected source visibility','reserveImprovementsPct':[q['relativeImprovementPct'] for q in valid],'modeChecks':checks,'limits':'State-level geometry/camera/texture equivalence test only for unchanged dusk/night. Current daytime holdout and walk actual renders validated. Original full .blend not overwritten. Neither full night nor full lifelike target claimed.'},indent=2));print('1327 selected day mode checks',checks,flush=True)
