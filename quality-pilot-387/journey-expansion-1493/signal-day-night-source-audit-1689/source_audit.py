"""Existing local source coverage, no network acquisitions or protected source reproduction."""
from pathlib import Path
from PIL import Image
import json,numpy as np,datetime,math,collections
O=Path(__file__).resolve().parent;J=O.parent;cp=json.load(open(J/'checkpoint-733-journey-geographic-and-source.json'));origin=cp['originWGS84'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];registered=json.load(open(J/'camera-registration-1505/journey-registered-poses-1505-private.json'));lookup={x['id']:x for x in registered};P=C[65,[0,2]]
def local(lat,lon):return np.array([(lon-origin['lon'])*origin['metersPerDegLon'],(origin['lat']-lat)*origin['metersPerDegLat']])
def latlon(p):return [origin['lat']-p[1]/origin['metersPerDegLat'],origin['lon']+p[0]/origin['metersPerDegLon']]
time=lambda x:datetime.datetime.fromtimestamp(x/1000,datetime.timezone(datetime.timedelta(hours=8))).isoformat()
near=[x for x in registered if np.linalg.norm(np.array(x['candidateCameraLocalM'])[[0,2]]-P)<170]
rows=[]
for seq in cp['captureInventory']['sequences']:
 if not any(r.startswith('west-')for r in seq['regions']):continue
 lo,la,hi,ha=seq['bounds'];p0=local(la,lo);p1=local(ha,hi);mn=np.minimum(p0,p1);mx=np.maximum(p0,p1);pt=(mn+mx)/2;closest=np.clip(P,mn,mx)
 rows.append({'sequence':seq['sequence'],'localTime':seq['localTime'],'count':seq['count'],'panoCount':seq['panoCount'],'maxWidth':seq['maxWidth'],'metadataLightingHeuristic':seq['inferredLighting'],'bboxCenterLatLon':[(la+ha)/2,(lo+hi)/2],'bboxCenterLocalXZ':pt.tolist(),'approxDistanceCenterToSource65M':float(np.linalg.norm(pt-P)),'minimumBboxDistanceToSource65M':float(np.linalg.norm(closest-P)),'registeredPoseCount':sum(x['sequence']==seq['sequence']for x in registered),'sourceEvidence':'CP733 metadata only; image directions and actual lighting not verified' if seq['panoCount']==0 else '2026 survey; actual local source crops verified visually as dusk; timestamp heuristic called it day'})
train=[]
for i in [60,62,63,64,65,66,67,68,69,70,73]:
 m=cams[i];reg=lookup.get(m['id'],{});train.append({'cameraIndex1559':i,'cameraLocalXYZ':C[i].tolist(),'latLon':latlon(C[i,[0,2]]),'distanceToSource65M':float(np.linalg.norm(C[i,[0,2]]-P)),'localTime':time(reg['capturedAt'])if 'capturedAt'in reg else None,'correctedPoseNPZ':'west-full-feature-refine-1559/west-full-corrected-1559-private.npz','actualCrop':f'signal-west-native-facade-1674/source{i}-west-photo-private.jpg','holdoutOfLatestLandmarkAudit': i in [62,70]})
# Small representative color samples in source65 from visually selected unoccluded patches. 
# Measured encoded photograph colors, not linear HDR lighting intensity or materials.
im=np.asarray(Image.open(J/'signal-west-native-facade-1674/source65-west-photo-private.jpg').convert('RGB'))
patch={
'west_high_sky_left':(174,7,190,33),
'west_high_sky_right':(780,5,849,28),
'west_horizon_gap':(171,110,186,148),
'historic_unlit_stone_facing':(253,119,264,137),
'asphalt_unoccluded':(355,345,387,351),
'foreground_dark_granite':(660,539,715,565),
'foreground_light_gray_slab':(431,531,457,548),
'warm_facade_entry_core':(404,274,411,281),
'visible_road_lamp_core':(632,212,639,218)
}
colors=[]
for k,(x0,y0,x1,y1)in patch.items():
 q=im[y0:y1,x0:x1].reshape(-1,3);colors.append({'region':k,'rawCropXYXY':[x0,y0,x1,y1],'medianEncodedSRGB8bit':np.median(q,axis=0).tolist(),'p95EncodedSRGB8bit':np.percentile(q,95,axis=0).tolist(),'pixelCount':len(q)})
out={'source65CameraLocalXYZ':C[65].tolist(),'source65LatLon':latlon(P),'nearRegisteredCountWithin170M':len(near),'nearRegisteredLocalHourCounts':dict(collections.Counter(time(x['capturedAt'])[:13]for x in near if 'capturedAt'in x)),'metadataSequenceMatrix':rows,'verifiedLocalDuskCrops':train,'sampledDuskEncodedColors':colors,'genericOvercastEvidence':json.load(open(J/'external-day-assets-1629/nearby-source-sky-public.json')),'localSourceLimits':'No distinct day/night source photographs or registered poses for this compact Signal scene found in restored workspace. Nonpanoramic Mapillary sequence inventory metadata only, no image download/calibration or direction check. Day/night material and lighting must remain inferred until actual relevant independent photos acquired. Do not use synthetic renders as measured references.'}
(O/'signal-lighting-source-matrix-public.json').write_text(json.dumps(out,indent=2))
print(json.dumps({'near':out['nearRegisteredLocalHourCounts'],'matrix':rows,'colors':colors},indent=2))
