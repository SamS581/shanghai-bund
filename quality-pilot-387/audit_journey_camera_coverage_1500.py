"""Audit restored full source originals and provider WGS84 positions.
No altitude, pose alignment, source visual coverage or walkable claim.
"""
import hashlib,json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'original-panoramas-1497';G=json.load(open(p/'journey-map-plan-1493-public.json'));D=json.load(open(d/'manifest-original-1497-private.json'));o=G['originWGS84'];rows=[]
for q in D:
 f=d/q['file'];assert f.stat().st_size==q['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==q['sha256']
 with Image.open(f)as im:assert im.size==(7680,3840);im.verify()
 m=q['metadata'];lon,lat=m['computed_geometry']['coordinates'];x=(lon-o['lon'])*o['metersPerDegLon'];z=(o['lat']-lat)*o['metersPerDegLat'];rot=m.get('computed_rotation');assert rot is not None and len(rot)==3
 rows.append({'id':q['id'],'sequence':q['sequence'],'role':q['role'],'sourceIndex':q['sourceIndex'],'providerLocalXZ':[x,z],'providerAltitude':m.get('computed_altitude'),'providerComputedRotation':rot,'sourceLicense':q['license']})
X=np.array([q['providerLocalXZ']for q in rows]);seq=[]
for s in sorted({q['sequence']for q in rows}):
 sel=[i for i,q in enumerate(rows)if q['sequence']==s];v=X[sel];step=np.linalg.norm(np.diff(v,axis=0),axis=1);seq.append({'sequence':s,'cameraCount':len(v),'train':sum(rows[i]['role']=='train-candidate'for i in sel),'reserves':sum(rows[i]['role']=='appearance-reserve'for i in sel),'capturePathLengthM':float(step.sum()),'medianCameraSpacingM':float(np.median(step)),'maxCameraSpacingM':float(step.max()),'localBoundsXZ':[v.min(0).tolist(),v.max(0).tolist()],'providerAltitudeAvailable':sum(rows[i]['providerAltitude']is not None for i in sel)})
west=np.array([q['providerLocalXZ']for q in rows if q['sequence']!='r2KyS04ZVvRltxAJsOonIe']);east=np.array([q['providerLocalXZ']for q in rows if q['sequence']=='r2KyS04ZVvRltxAJsOonIe'])
old=np.array([[q['cameraLocalM'][0],q['cameraLocalM'][2]]for q in json.load(open('capture/poses.json'))['poses']]);end=G['anchors']['bund_existing_south']['localXZ'];ferry=G['anchors']['jinling_ferry_stop']['localXZ'];ring=G['anchors']['pearl_ring_viewpoint']['localXZ'];tree=cKDTree(west);a=next(q for q in G['mappedFootpathCandidates']if q['from']=='bund_existing_south'and q['to']=='jinling_ferry_stop');v=np.asarray(a['polylineXZ']);dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))];t=np.arange(0,dist[-1]+.1,1.);P=np.column_stack([np.interp(t,dist,v[:,i])for i in (0,1)]);err=tree.query(P)[0]
rep={'verifiedOriginals':len(D),'verifiedBytes':sum(q['bytes']for q in D),'sequences':seq,'oldCaptureNearestNewWestM':float(cKDTree(old).query(west)[0].min()),'existingSouthEndpointNearestNewWestM':float(tree.query(end)[0]),'jinlingFerryMappedStopNearestNewWestM':float(tree.query(ferry)[0]),'pearlRingMappedViewpointNearestPhotoM':float(cKDTree(east).query(ring)[0]),'mappedWestCandidatePathCoverage':{'samples':len(t),'within5M':float(np.mean(err<=5)),'within10M':float(np.mean(err<=10)),'within20M':float(np.mean(err<=20)),'medianNearestCameraM':float(np.median(err)),'maxNearestCameraM':float(err.max())},'limits':'Actual original file checksums and provider computed geographic poses, no independent calibration, capture altitude, scale or walk geometry assertion. Nearest camera distance is not visual coverage.'}
(d/'camera-coverage-1500-public.json').write_text(json.dumps(rep,indent=2));(d/'provider-camera-1500-private.json').write_text(json.dumps(rows,indent=2));print(rep,flush=True)
