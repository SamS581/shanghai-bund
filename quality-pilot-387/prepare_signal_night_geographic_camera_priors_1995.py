"""Estimate local coordinate priors from authorized capture metadata, not
a calibrated night camera. No raw coordinates in the public summary."""
from pathlib import Path
import json,numpy as np
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967'
cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
rows=[];geo=[]
for i,c in enumerate(cams):
 p=J/'original-panoramas-1497'/f"{c['id']}-metadata-private.json"
 if not p.exists():continue
 m=json.loads(p.read_text())['metadata'];g=m.get('computed_geometry') or m.get('geometry')
 if not g:continue
 geo.append(g['coordinates']);rows.append(i)
rows=np.array(rows);geo=np.array(geo);center=np.median(geo,axis=0);scale=np.array([111319.49*np.cos(np.deg2rad(center[1])),-111132.]);P=(geo-center)*scale;off=np.median(C[rows][:,[0,2]]-P,axis=0)
err=np.linalg.norm(P+off-C[rows][:,[0,2]],axis=1);print('anchor count and median/p90',len(rows),np.percentile(err,[50,90]))
src=J/'signal-day-night-source-audit-1689/acquired-lighting-private';data=json.loads((src/'api-acquisition-private.json').read_text());anchors=[]
for rec in data['verified']:
 if rec['group']!='night':continue
 m=rec['metadata'];g=m.get('computed_geometry')or m.get('geometry');p=(np.array(g['coordinates'])-center)*scale+off;near=int(np.argmin(np.linalg.norm(C[:,[0,2]]-p,axis=1)))
 anchors.append({'file':rec['file'],'priorLocalXZ':p.tolist(),'nearestDuskIndex':near,'nearestDuskDistanceM':float(np.linalg.norm(C[near,[0,2]]-p)),'computedCompass':m.get('computed_compass_angle'),'computedRotation':m.get('computed_rotation')})
 print('source',len(anchors),'nearest station/distance',near,anchors[-1]['nearestDuskDistanceM'])
(O/'nearby-night-geographic-priors-private.json').write_text(json.dumps({'limits':'GPS/local offset inferred from dusk corrected poses; no camera focal/orientation calibration. Do not treat as precise same-location benchmark.','anchors':anchors,'anchorRows':rows.tolist(),'offset':off.tolist()},indent=2))
(O/'nearby-night-geographic-priors-public.json').write_text(json.dumps({'limits':'Geographic initialization only, distinct source exposure and unknown camera intrinsics.','availableAnchorCount':len(rows),'anchorResidualMedianM':float(np.median(err)),'anchorResidualP90M':float(np.percentile(err,90)),'nightViewCount':len(anchors),'nearestDuskCameraDistanceRangeM':[min(a['nearestDuskDistanceM']for a in anchors),max(a['nearestDuskDistanceM']for a in anchors)]},indent=2))
