from pathlib import Path
import numpy as np,json,datetime
from PIL import Image
O=Path(__file__).resolve().parent;A=O/'acquired-lighting-private'
data=json.load(open(A/'api-acquisition-private.json'));base=json.load(open(O/'signal-lighting-source-matrix-public.json'));cp=json.load(open(O.parent/'journey-map-plan-1493-public.json'))['originWGS84'];P=np.array(base['source65CameraLocalXYZ'])[[0,2]]
def sample(im,xy):
 # Use normalized 900x675 image representative swatches; no raw pixels in report, display-referred JPEG only.
 x0,y0,x1,y1=xy;q=im[y0:y1,x0:x1].reshape(-1,3)
 return {'medianEncodedSRGB8bit':np.median(q,axis=0).tolist(),'p95EncodedSRGB8bit':np.percentile(q,95,axis=0).tolist(),'pixelCount':len(q)}
# Manually inspected first two northward photos with representative unobstructed sky at upper and above horizon.
# Third/fourth show direct dry-stone lamp pools, but dynamic pedestrians and glare invalidate simple albedo estimation.
patches={
'1103424258337184':{'upperSky':(350,55,450,120),'horizonHaze':(435,235,485,270),'pavementPatchA':(435,565,480,610),'pavementPatchB':(545,500,575,530),'whiteLampGlareCore':(731,261,746,278)},
'812503328459109':{'upperSky':(350,55,450,120),'horizonHaze':(430,220,465,255),'pavementPatchA':(390,580,430,625),'pavementPatchB':(525,480,570,510),'whiteLampGlareCore':(555,312,564,323)},
'1195599919340007':{'upperSky':(350,55,450,120),'horizonHaze':(450,215,485,250)},
'1105748574902522':{'diffuseDryAsphalt':(200,520,620,625),'representativePlanterOffWhite':(118,382,174,410),'springCanopyLeaves':(580,60,640,120),'yellowCurbStripe':(343,442,367,448),'diffusePaleSkyGap':(402,271,430,293)},
'29144934275176698':{'clearSkyAwayFromSun':(512,35,565,85),'roadAwayFromVehicles':(535,306,570,336)},
'2395416677858798':{'clearSkyAwayFromSun':(510,20,545,55)},
'1383524103208155':{'upperSky':(350,55,450,120),'horizonHaze':(450,213,500,244)}
}
out=[]
for row in data['verified']:
 m=row['metadata'];loc=m.get('computed_geometry',m.get('geometry'))['coordinates'];latlon=[loc[1],loc[0]];xz=np.array([(loc[0]-cp['lon'])*cp['metersPerDegLon'],(cp['lat']-loc[1])*cp['metersPerDegLat']])
 im=np.array(Image.open(A/row['file']).convert('RGB').resize((900,675)))
 report={'sourceId':m['id'],'group':row['group'],'computedCompassDegrees':m.get('computed_compass_angle'),'WGS84LatLon':latlon,'localXZ':xz.tolist(),'approxDistanceToSource65M':float(np.linalg.norm(xz-P)),'originalDimensions':row['decodedDimensions'],'sourceCaptureTimeLocal':datetime.datetime.fromtimestamp(m['captured_at']/1000,datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'license':row['license'],'bytes':row['bytes'],'sha256':row['sha256'],'independentlyRegisteredPose':False}
 if m['id'] in patches:report['approxEncodedColorSwatches']={k:sample(im,xy)for k,xy in patches[m['id']].items()}
 out.append(report)
(O/'lighting-acquired-evidence-public.json').write_text(json.dumps({'verifiedCount':len(out),'sources':out,'limitations':'Photo encoded JPEG exposure, not HDR radiance or illuminance. Compass and positions supplied by service, not independently calibrated; heading can be wrong, see contact sheets. Night motion blur and dynamic visitors prevent static pose/texture calibration. Original images, contact sheets, source metadata owner-only.'},indent=2))
print(json.dumps(out,indent=2))
