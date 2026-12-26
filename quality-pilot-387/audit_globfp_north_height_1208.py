"""Independent 2020 3D-GloBFP footprint-height estimates (Che et al.,
https://doi.org/10.5281/zenodo.15487037, CC BY 4.0, tiles 2433/2435).
Use exact polygon overlap and OSM explicit-height controls. No geometry selection."""
from pathlib import Path
from osgeo import ogr,osr
import numpy as np,json,xml.etree.ElementTree as ET
p=Path('quality-pilot-387');d=p/'north-context-1016/white-panels-1199'
ds=ogr.Open(str(d/'globfp-subset-1208.geojson'));layer=ds.GetLayer();S=osr.SpatialReference();S.ImportFromEPSG(4326);S.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER);M=osr.SpatialReference();M.ImportFromEPSG(32651);M.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER);tx=osr.CoordinateTransformation(S,M)
source=[]
for f in layer:
 g=f.GetGeometryRef().Clone();g.Transform(tx)
 if not g.IsValid():g=g.MakeValid()
 if g.IsEmpty() or g.GetArea()<=0:continue
 h=f.GetField('Height')
 if h is None or h<=0:continue
 source.append((g,h,int(f.GetField('tile')),g.GetEnvelope()))
root=ET.parse(d/'osm-small-area-1205-public.osm').getroot();nodes={e.attrib['id']:(float(e.attrib['lon']),float(e.attrib['lat'])) for e in root.findall('node')};G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));lookup={v['object'].split()[-1]:i for i,v in enumerate(G)};rows=[];controls=[]
for e in root.findall('way'):
 id=e.attrib['id'];tags={t.attrib['k']:t.attrib['v'] for t in e.findall('tag')};refs=[n.attrib['ref'] for n in e.findall('nd')]
 if len(refs)<4 or refs[0]!=refs[-1] or not all(k in nodes for k in refs) or not ('building' in tags or 'building:part' in tags):continue
 ring=ogr.Geometry(ogr.wkbLinearRing)
 for n in refs:
  x,y,_=tx.TransformPoint(*nodes[n]);ring.AddPoint_2D(x,y)
 poly=ogr.Geometry(ogr.wkbPolygon);poly.AddGeometry(ring)
 if not poly.IsValid() or poly.GetArea()<50:continue
 bounds=poly.GetEnvelope();cand=[]
 for g,h,t,b in source:
  if b[0]>bounds[1] or b[1]<bounds[0] or b[2]>bounds[3] or b[3]<bounds[2]:continue
  if not g.Intersects(poly):continue
  area=g.Intersection(poly).GetArea()
  if area<5:continue
  iou=area/(poly.GetArea()+g.GetArea()-area);cov=area/poly.GetArea();own=area/g.GetArea();cen=g.Centroid().Distance(poly.Centroid())
  cand.append({'heightM':h,'IoU':iou,'footprintCoverage':cov,'sourceFootprintCoverage':own,'sourceAreaM2':g.GetArea(),'overlapM2':area,'centroidOffsetM':cen,'sourceTile':t})
 if not cand:continue
 cand=sorted(cand,key=lambda x:x['IoU'],reverse=True)
 i=lookup.get(id);r={'OSMWay':id,'sceneIndex':i,'name':tags.get('name:en',tags.get('name')),'OSMHeightTagM':tags.get('height'),'OSMFloors':tags.get('building:levels'),'OSMAreaM2':poly.GetArea(),'best':cand[0],'matches':cand[:12]}
 if i is not None:r['priorSceneHeightAboveBaseM']=float(np.ptp(np.asarray(G[i]['V'])[:,1]))
 rows.append(r)
 try:h=float(tags.get('height'))
 except (ValueError,TypeError):continue
 if cand[0]['IoU']>=.35:controls.append({'OSMWay':id,'sceneIndex':i,'tagM':h,'heightM':cand[0]['heightM'],'IoU':cand[0]['IoU']})
A=np.asarray([[q['tagM'],q['heightM']] for q in controls]);summary={'n':len(controls),'MAEM':float(abs(A[:,0]-A[:,1]).mean()) if len(A) else None,'medianAbsDifferenceM':float(np.median(abs(A[:,0]-A[:,1]))) if len(A) else None}
out={'source':'Che et al 2024 ESSD 16:5357-5374 and 2025 dataset 3D-GloBFP CC BY 4.0 https://doi.org/10.5281/zenodo.15487037; official Figshare tiles 2433 and 2435. OSM ODbL 1.0 control footprints and tagged heights.','sourceFootprintsCount':len(source),'controls':controls,'controlSummary':summary,'rows':rows,'limitations':'Modeled 2020, not direct survey; overlap and source height controls checked before possible use; no source photo or fit/holdout selection.'}
(d/'globfp-1208-public.json').write_text(json.dumps(out,indent=2))
print('controls',summary,controls);print('targets',json.dumps([{'i':r['sceneIndex'],'prior':r.get('priorSceneHeightAboveBaseM'),'match':r['best'],'extra':r['matches'][:3]} for r in rows if r['sceneIndex'] in [25,90,101,110,86,183,78,84,85,96,208,209]],indent=1))
