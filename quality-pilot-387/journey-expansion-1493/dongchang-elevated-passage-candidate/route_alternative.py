"""Independent graph audit: documented Dongchang elevated public route can bridge
previously unmapped road portions. Do NOT infer exact pedestrian legality from
cycleway centerlines or treat node transitions as surveyed level continuity.
"""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
p=D.parents[1]
# reuse original planning graph build in memory, never overwrite CP733.
src=(p/'plan_connected_shanghai_journey_1493.py').read_text().split('# Route via actual government Citywalk East bank itinerary.')[0]
# Add documented structure's mapped cycle centerline as a distinct qualified
# "architectural public-use evidence" candidate only. Not infer general cycle access.
# The original explicit foot map flag is preserved for reports.
src=src.replace("if h=='cycleway' and foot not in ('yes','designated','permissive'):continue",
"""bridge_documented=(h=='cycleway' and id in ('1168223631','964420075','964420076','1167918418'))
 if h=='cycleway' and foot not in ('yes','designated','permissive') and not bridge_documented:continue
 map_foot=explicit
 if bridge_documented:explicit=True""")
src=src.replace("'footEvidence':explicit,","'footEvidence':explicit,'mapExplicitFootEvidence':map_foot,'architectPublicUseEvidence':bridge_documented,")
# Original graph builder requires CWD=repository root (same as normal).
import os
os.chdir(D.parents[2])
exec(compile(src,'original-CP733-in-memory','exec'))
results=[]
for start in ['dongchang_ferry_stop','dongchang_night_ferry_stop']:
 for strict in [True,False]:
  r=dijkstra(start,'pearl_ring_viewpoint',strict);r['architectSourcePublicUseLengthM']=sum(x['lengthM']for x in r.get('edges',[]) if x.get('architectPublicUseEvidence'));r['explicitMappedPedestrianLengthM']=sum(x['lengthM']for x in r.get('edges',[]) if x.get('mapExplicitFootEvidence'));results.append(r)
# Record all layer changes and bridge path identities, preserve unverified roads.
rep={'source':'https://www.archdaily.com/989259/dongchang-elevated-passage-atelier-z-plus',
'qualifyingConstraint':'Author architect documents separated walking/running/cycling public bridge. The mapped cycleway line provides bridge topology only; actual pedestrian path, ramp and exact levels are not confirmed.',
'allowedBridgeWayIds':['1168223631','964420075','964420076','1167918418'],
'results':results,
'limits':'Graph topology candidate only, not playable/verified accessible. Map footEvidence extended by documented bridge use but not exact legal/permitted lanes. Shared nodes and layer labels do not confirm physical path elevations or open access.'}
(D/'route-alternative-public.json').write_text(json.dumps(rep,indent=2))
for r in results:print({k:v for k,v in r.items()if k not in('edges','polylineXZ')})
