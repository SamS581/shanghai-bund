"""Compare train-only roof estimate with previously verified public map/DSM.
Not a map association, roof-to-ground estimate, or geometry candidate."""
from osgeo import ogr,gdal
import json,numpy as np,math
from pathlib import Path
D=json.load(open('CP1370-north-three-tower-roof-fit-training-private.json'));B=json.load(open('restore/map-reference/CP1316/overture-building-00483-public-wkb.json'))['features'];old=json.load(open('quality-pilot-387/osm-extent-432/buildings-433.json'))['buildings']
O=(121.48613,31.2397);S=(111320*math.cos(math.radians(O[1])),111125)
def cv(x):
 if isinstance(x[0],(float,int)):return [(x[0]-O[0])*S[0],(x[1]-O[1])*S[1]]
 return [cv(y)for y in x]
def project(b):
 a=json.loads(ogr.CreateGeometryFromWkb(bytes.fromhex(b['geometry'])).ExportToJson());a['coordinates']=cv(a['coordinates']);return ogr.CreateGeometryFromJson(json.dumps(a))
def olddist(v,p):
 w=np.roll(v,-1,axis=0);d=w-v;f=np.clip(np.sum((p-v)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-9),0,1);return float(np.min(np.linalg.norm(v+f[:,None]*d-p,axis=1)))
ds=gdal.Open('restore/map-reference/public-north/copernicus-dsm-30m.tif');a=ds.ReadAsArray();gt=ds.GetGeoTransform();h,w=a.shape;yy,xx=np.mgrid[:h,:w];X=(gt[0]+(xx+.5)*gt[1]-O[0])*S[0];Y=(gt[3]+(yy+.5)*gt[5]-O[1])*S[1]
G=[(b,project(b))for b in B];report={}
for name in ['left','right']:
 p=np.mean([D['fits'][name+'-0']['pointWorld'],D['fits'][name+'-1']['pointWorld']],axis=0);pt=ogr.Geometry(ogr.wkbPoint);pt.AddPoint_2D(*p[:2]);near=[];large=[];height=[];r=np.sqrt((X-p[0])**2+(Y-p[1])**2);q=a[(r<250)&np.isfinite(a)]
 for b,g in G:
  dist=g.Distance(pt);ht=b['height']or 0;fl=b['num_floors']or 0;area=g.GetArea()
  if dist<500 and (ht>100 or fl>=30):height.append((dist,ht,fl,b['id']))
  if dist<500 and area>3000:large.append(dict(distanceM=dist,areaM2=area,id=b['id']))
  if dist<250:near.append(dict(distanceM=dist,areaM2=area,heightM=b['height'],floors=b['num_floors'],id=b['id']))
 report[name]=dict(sourceEstimatedRoofDatumM=float(p[2]),oldMappedNearestRingM=min(olddist(np.array(b['ring'])*[1,-1],p[:2])for b in old),overtureWithin250M=len(near),overtureNearestLargeFootprintM=min(x['distanceM']for x in large),overtureHeightOrFloorSupportWithin500M=len(height),availableDSMSamplesWithin250M=len(q),historicalDSMSurfaceMaxM=float(q.max()),historicalDSMSurfaceP90M=float(np.quantile(q,.9)),largeCandidates=large,nearCandidates=sorted(near,key=lambda x:x['distanceM'])[:8])
out=dict(mapFootprints=len(B),priorMapFootprints=len(old),towers=report,limits='Directional train and held roof reprojectability does not establish metric ground. Overture height sparse and DSM historical surface, not surveyed terrain; absence is not proof a structure never exists. No reliable footprint/height association and known control disparity; reject new geometry.')
Path('CP1370-north-roof-map-ground-conflict-private.json').write_text(json.dumps(out,indent=2));print({n:{k:v for k,v in q.items()if k not in ('largeCandidates','nearCandidates')}for n,q in report.items()})
