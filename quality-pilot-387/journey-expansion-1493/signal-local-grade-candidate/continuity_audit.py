exec(open('fit_landing_corners.py').read().split('rows={}')[0])
# Correctly identifiable corner on planted bed near street, from preexisting written picks.
# Frame60 was initially mispicked and not used; use frame62 as a different check where corner is clear.
tries=[
 ('planted_strip_north_near_corner',{57:[920,233],58:[735,185],59:[498,237],61:[330,284]},{62:[275,310]}),
 # for the extreme dark-band corner, earlier 57 & 58 are a different end once the camera crosses the edge; exclude
 ('dark_band_north_tip_unresolved',{59:[607,268],60:[528,286],61:[469,298]},{62:[421,318]}),
]
rows=[]
for k,obs,checks in tries:
 p,e=fit(obs);l={i:float(np.linalg.norm(project(C[i],fit({j:q for j,q in obs.items()if i!=j})[0],target)-xy))for i,xy in obs.items()};ev={i:float(np.linalg.norm(project(C[i],p,target)-q))for i,q in checks.items()}
 rows.append({'feature':k,'xyzCandidate':p.tolist(),'trainMedianPx':float(np.median(list(e.values()))),'trainMaxPx':float(max(e.values())),'leaveOneOutMedianPx':float(np.median(list(l.values()))),'separateRefinedFrameChecks':ev,'selectedForNavigation':False});print(rows[-1])
report={'title':'Signal lower route continuity audit, local source geometry only','nearStairGroundFeatureTrials':rows,'sourceEvidence':'2026-11-20 Mapillary andreymaznyak CC BY-SA 4.0. Elevated capture camera Y~1.1m, upper grade candidate −2.95m, lower grade around −6.3m. Source photos visibly show pedestrians descending upper flight and others crossing lower plaza. Distant lower surface and exact lower stair foot hidden by near rail/wall/body occlusions. Plant row and band end belong to visible plaza, not a directly identified stair-foot landing. No image-derived continuous lower access route.'}
report['publicEvidence']=[
 {'url':'https://www.shanghai.gov.cn/nw9822/20200906/0001-9822_361953.html','evidence':'Official 2009 release described 2,566m² plaza around Signal Tower and three longitudinal pedestrian space layers. It does not provide as-built exact stair dimensions or public entrance connection.'},
 {'url':'https://ghzyj.sh.gov.cn/ghgs/20191231/0032-174998.html','evidence':'2008 official plan documented multi-level platforms, plazas, slope links and generally surface pedestrian crossings. Historical design intent only.'},
 {'url':'https://www.openstreetmap.org/way/909084827','evidence':'Mapped longitudinal paving-stone footway; no layer tag in captured map. Cannot substitute for surveyed lower alignment.'},
 {'url':'https://www.openstreetmap.org/way/914661627','evidence':'Mapped footway loop to Jinling ferry stop, foot/bicycle yes and motor_vehicle no. Not evidence of lower staircase connector.'},
 {'url':'https://www.openstreetmap.org/way/745201532','evidence':'Mapped marked crossing west of plaza, about X155.71,Z523.56 to X132.16,Z544.94. No mapped source grade connecting it to observed stair; do not use as inferred route.'},
 {'url':'https://www.openstreetmap.org/way/178412241','evidence':'Named Bund Parking Lot Entrance service way. Do not assume pedestrian crossing or public ferry access.'},
 {'url':'https://www.openstreetmap.org/way/53669861','evidence':'Bund Tunnel explicitly tagged foot=no; other adjacent mapped underground trunk lanes also foot=no.'}]
report['selectedGeometry']=['local-grade-geometry-v1-private.npz','upper-stair-visible-geometry-v1-private.npz']
report['explicitExclusions']=['No lower-flight toe or as-built intermediate landing measured','No route cut into existing deck','No pedestrian access inferred through parking entrance or motor tunnel','No street-connection topology from OSM','No overall plaza grade extrapolated between physically separated measurements','No raw user/third-party photographs distributed']
(O/'continuity-audit-public.json').write_text(json.dumps(report,indent=2))
