"""CP1301 source-gated conditional water-level geometry-only experiment.
Preserve materials, lights, rail/walkway/other objects. Do not render if
deck/shore/dock clearance needs further examination."""
import bpy,numpy as np,json,re
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
NAMES=('2004 public-map north scenic water','1691 separate physical trial water datum','2004 supported near-river geometric ripple pilot')
def world_points(o):
 v=np.empty(len(o.data.vertices)*3,dtype=np.float32);o.data.vertices.foreach_get('co',v);M=np.asarray(o.matrix_world);return v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
def build(apply=False):
 D=json.load(open(R/'original-corridor-waterline-anchored-datum-fit-private.json'));assert D['passHeldout'] and len(D['results']['holdout'])==6 and all(q['conditionalMedianPx']<q['oldMedianPx'] for q in D['results']['holdout'])
 old=float(D['oldCacheDatumM']);new=float(D['conditionalDatumM']);dz=new-old;assert 0<dz<5.
 s=bpy.context.scene;ref=bpy.data.materials['2004 original corridor nonperiodic dusk river trial'];objects=[]
 for name in NAMES:
  o=bpy.data.objects[name];V=world_points(o);z=V[:,2];assert np.ptp(z)<.001 and abs(float(np.median(z))-old)<.08 and any(m==ref for m in o.data.materials)
  objects.append(dict(name=name,vertices=len(V),priorZ=float(np.median(z)),candidateZ=float(np.median(z)+dz),materials=[m.name for m in o.data.materials]))
 # Preserve exact deck geometry and ensure source-backed shoreline and
 # walkable deck are physically above candidate water, including seams.
 deck=[]
 for reg in ('first','second','third','fourth','fifth','sixth'):
  o=bpy.data.objects.get(f'2004 {reg} corridor corridor refined upper promenade paving')
  if o is not None:
   V=world_points(o);clear=float(V[:,2].min()-new);deck.append(dict(region=reg,vertices=len(V),minimumClearanceM=clear));assert clear>1.
  p=R/f'original-corridor-{reg}-refined-deck-private.json'
  if p.exists():
   q=json.load(open(p));shore=np.asarray(q['shore']);assert float(np.min(shore[:,2])-new)>1.
 assert len(deck)>=4
 # Inspect all semantic waterfront structures; report crossings separately.
 # The source water plane can legitimately intersect vertical quay faces but
 # should not overtop walkable caps or working surfaces. Do not silently move
 # land, vessels, stairs, docks, lights or rail objects to accommodate it.
 contexts=[]
 pat=re.compile(r'(?i)(seawall|river.?wall|shore|embankment|quay|dock|gangway|landing|ferry|pier|pontoon|river.?bank)')
 surface=re.compile(r'(?i)(dock.*(floor|deck|platform|landing)|landing.*(floor|deck|platform)|pontoon.*(deck|floor)|gangway|quay.*(deck|floor))')
 for o in s.objects:
  if o.type!='MESH' or o.hide_render or o.name in NAMES or not pat.search(o.name):continue
  V=world_points(o);lo,hi=float(np.min(V[:,2])),float(np.max(V[:,2]));cross=lo<new<hi;raisedInto=(old<lo<new or old<hi<new or cross)
  if not raisedInto:continue
  contexts.append(dict(name=o.name,vertices=len(V),minZ=lo,maxZ=hi,crossesCandidatePlane=bool(cross),semanticWalkable=bool(surface.search(o.name)),newWaterAboveTop=bool(old<hi<=new)))
 blockers=[q for q in contexts if q['semanticWalkable'] and q['newWaterAboveTop']]
 tentative=[q for q in contexts if q['semanticWalkable'] and q['minZ']<new]
 audit=dict(oldDatumM=old,conditionalDatumM=new,changeM=dz,waterObjects=objects,deckClearance=deck,waterfrontContext=contexts,walkableBlockers=blockers,conditionalWalkableIntersections=tentative,geometryAuditPass=not blockers and not tentative,geometryUnchangedExceptWater=True,lightingAndMaterialsUnchanged=True,limits='Conditional source-fitted elevation, not surveyed tide. Review waterfront crossing audit before render.')
 (R/'original-corridor-waterline-geometry-only-clearance-private.json').write_text(json.dumps(audit,indent=2))
 if not apply:return audit
 assert audit['geometryAuditPass'],'Water plane intersects possible working dock/gangway; do not select or render until reviewed'
 for name in NAMES:
  o=bpy.data.objects[name];M=o.matrix_world.copy();M.translation.z+=dz;o.matrix_world=M
 bpy.context.view_layer.update()
 for q in objects:
  o=bpy.data.objects[q['name']];assert abs(float(np.median(world_points(o)[:,2]))-q['candidateZ'])<1.e-4;assert [m.name for m in o.data.materials]==q['materials']
 return audit
