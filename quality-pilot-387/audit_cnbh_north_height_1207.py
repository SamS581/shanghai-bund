"""Sample nationally published 2020 CNBH10m estimates at mapped OSM footprints.
CC BY 4.0 Wu (2023), https://doi.org/10.5281/zenodo.7923866.
Not a direct height survey; report explicit height-tag controls before use.
Run with system Python (GDAL/OGR).
"""
from pathlib import Path
from osgeo import gdal,ogr,osr
import xml.etree.ElementTree as ET
import numpy as np,json
p=Path('quality-pilot-387');d=p/'north-context-1016/white-panels-1199'
s=p/'white-panels-1199/cnbh-1207/CNBH10m_X121Y31.tif'
ds=gdal.Open(str(s)); assert ds
src=osr.SpatialReference();src.ImportFromEPSG(4326);src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
dst=ds.GetSpatialRef();dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
tx=osr.CoordinateTransformation(src,dst)
gt=ds.GetGeoTransform();inv=gdal.InvGeoTransform(gt)
points=[]
for lon,lat in [(121.485,31.245),(121.494,31.254),(121.485,31.254),(121.494,31.245)]:
 x,y,_=tx.TransformPoint(lon,lat);points.append(gdal.ApplyGeoTransform(inv,x,y))
xy=np.array(points); col,row=np.floor(xy.min(0)).astype(int)-10; endcol,endrow=np.ceil(xy.max(0)).astype(int)+10
A=ds.ReadAsArray(int(col),int(row),int(endcol-col),int(endrow-row)); assert A.ndim==2
x0,y0=gdal.ApplyGeoTransform(gt,int(col),int(row)); subgt=(x0,gt[1],gt[2],y0,gt[4],gt[5]); nd=ds.GetRasterBand(1).GetNoDataValue()
mem=gdal.GetDriverByName('MEM').Create('',A.shape[1],A.shape[0],1,gdal.GDT_Byte);mem.SetGeoTransform(subgt);mem.SetProjection(dst.ExportToWkt())
root=ET.parse(d/'osm-small-area-1205-public.osm').getroot(); nodes={e.attrib['id']:(float(e.attrib['lon']),float(e.attrib['lat'])) for e in root.findall('node')}
D=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json')); lookup={q['object'].split()[-1]:i for i,q in enumerate(D)}
rows=[]; grid={}
for e in root.findall('way'):
 id=e.attrib['id'];tags={t.attrib['k']:t.attrib['v'] for t in e.findall('tag')};refs=[n.attrib['ref'] for n in e.findall('nd')]
 if len(refs)<4 or refs[0]!=refs[-1] or not all(k in nodes for k in refs) or not ('building' in tags or 'building:part' in tags): continue
 pts=[nodes[n] for n in refs];ring=ogr.Geometry(ogr.wkbLinearRing)
 for lon,lat in pts:
  x,y,_=tx.TransformPoint(lon,lat);ring.AddPoint_2D(x,y)
 poly=ogr.Geometry(ogr.wkbPolygon);poly.AddGeometry(ring)
 if not poly.IsValid() or poly.GetArea()<80:continue
 lyrDS=ogr.GetDriverByName('Memory').CreateDataSource('mem');lyr=lyrDS.CreateLayer('poly',dst,ogr.wkbPolygon);ft=ogr.Feature(lyr.GetLayerDefn());ft.SetGeometry(poly);lyr.CreateFeature(ft)
 b=mem.GetRasterBand(1);b.Fill(0);gdal.RasterizeLayer(mem,[1],lyr,burn_values=[1]);mask=b.ReadAsArray().astype(bool)
 valid=mask&np.isfinite(A)&(A>0)&(A!=nd)
 a=A[valid]
 if not len(a):continue
 ps=np.percentile(a,[10,25,50,75,90,95,100]).tolist(); i=lookup.get(id)
 r={'OSMWay':id,'sceneIndex':i,'name':tags.get('name:en',tags.get('name')),'sourceHeightTagM':tags.get('height'),'sourceFloors':tags.get('building:levels'),'footprintAreaM2':round(poly.GetArea(),1),'pixelCount':int(mask.sum()),'heightPositiveCount':int(len(a)),'estimatedHeightQuantiles_10_25_50_75_90_95_maxM':ps}
 if i is not None:r['priorSceneHeightAboveBaseM']=float(np.ptp(np.asarray(D[i]['V'])[:,1]))
 rows.append(r)
 if i in [25,90,101,110,86,183,78,84,85,96,208,209]:
  yi,xi=np.where(valid); gl=tx.GetInverse()
  q=[]
  for y,x in zip(yi,xi):
   xx,yy=gdal.ApplyGeoTransform(subgt,float(x)+.5,float(y)+.5);lon,lat,_=gl.TransformPoint(xx,yy);q.append([(lon-121.48613468)*95183.2,(31.23969986-lat)*111324.7,float(A[y,x])])
  grid[str(i)]=q
control=[]
for r in rows:
 try:h=float(r['sourceHeightTagM'])
 except (ValueError,TypeError):continue
 if r['heightPositiveCount']<4:continue
 control.append({'sceneIndex':r['sceneIndex'],'OSMWay':r['OSMWay'],'tagM':h,'estimatedHeightP90M':r['estimatedHeightQuantiles_10_25_50_75_90_95_maxM'][4]})
out={'source':'Wanben Wu (2023), CNBH-10 m, 2020 estimates, CC BY 4.0 https://doi.org/10.5281/zenodo.7923866; OSM ODbL 1.0 footprint and published tags; estimates not measured height contours','gridTransform':subgt,'projection':dst.GetName(),'noData':nd,'control':control,'rows':rows,'limits':'All valid positive pixels whose centers lie in OSM footprints. Coarse RF estimates may understate high-rise and reflect 2020 vs later buildings. Controls are OSM reported heights, not independently surveyed ground truth.'}
(d/'cnbh-1207-public.json').write_text(json.dumps(out,indent=2));(d/'cnbh-1207-private.json').write_text(json.dumps(grid))
print('controls',control); print('targets',[r for r in rows if r['sceneIndex'] in [25,90,101,110,86,183,78,84,85,96,208,209]])
