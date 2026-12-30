"""Source-conditioned northern geographic context. Run with GDAL + SciPy, no native scene access."""
from osgeo import ogr,gdal,osr
import numpy as np, json, glob, math, xml.etree.ElementTree as ET
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parent
O=(121.48613,31.2397)
S=(111320*math.cos(math.radians(O[1])),111125)
WATER_Z=-7.3034 # conditionally fitted CP1303, not surveyed tide
EXT=(700,1344,3800,2800)
def read(role):
    return [r for f in sorted(P.glob(f'overture-{role}-*-public-wkb.json')) for r in json.load(f.open())['features']]
def xy(lon,lat):
    return ((lon-O[0])*S[0],(lat-O[1])*S[1])
def project(g):
    d=json.loads(g.ExportToJson())
    def cv(x):
        if isinstance(x[0],(float,int)): return xy(*x[:2])
        return [cv(y) for y in x]
    d['coordinates']=cv(d['coordinates'])
    return ogr.CreateGeometryFromJson(json.dumps(d))
def raw(r):return ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry']))
def polys(g):
    if not g or g.IsEmpty():return
    if g.GetGeometryName()=='POLYGON':yield g
    elif g.GetGeometryName() in ('MULTIPOLYGON','GEOMETRYCOLLECTION'):
        for c in g: yield from polys(c)
def poly_union(gs):
    m=ogr.Geometry(ogr.wkbMultiPolygon)
    for g in gs:
        for p in polys(g):m.AddGeometry(p)
    return m.UnionCascaded()
def polygon(points):
    r=ogr.Geometry(ogr.wkbLinearRing)
    for x,y in points:r.AddPoint_2D(float(x),float(y))
    r.CloseRings(); p=ogr.Geometry(ogr.wkbPolygon);p.AddGeometry(r);return p
def box(x0,y0,x1,y1):return polygon([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
def record_id(r):return next((s['record_id'] for s in r['sources'] if s.get('record_id')),None)
def rasterize(gs,ds):
    w,h=ds.RasterXSize,ds.RasterYSize
    mem=gdal.GetDriverByName('MEM').Create('',w,h,1,gdal.GDT_Byte)
    mem.SetGeoTransform(ds.GetGeoTransform());mem.SetProjection(ds.GetProjection())
    vec=ogr.GetDriverByName('Memory').CreateDataSource('')
    sr=osr.SpatialReference();sr.ImportFromEPSG(4326);sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ly=vec.CreateLayer('mask',sr,ogr.wkbUnknown)
    for g in gs:
        f=ogr.Feature(ly.GetLayerDefn());f.SetGeometry(g);ly.CreateFeature(f)
    gdal.RasterizeLayer(mem,[1],ly,burn_values=[1],options=['ALL_TOUCHED=TRUE'])
    return mem.ReadAsArray().astype(bool)
R=read('water'); L=read('land'); B=read('building'); D=read('segment')
assert len(R)==24 and len(L)==135 and len(B)==7455 and len(D)==2174
old=ET.parse(P/'verified-old/river-way-71118583.osm').getroot()
nodes={n.attrib['id']:xy(float(n.attrib['lon']),float(n.attrib['lat'])) for n in old.findall('node')}
way=next(w for w in old.findall('way') if w.attrib['id']=='71118583')
prior=polygon([nodes[n.attrib['ref']] for n in way.findall('nd')])
wold=next(project(raw(r)) for r in R if record_id(r) and record_id(r).startswith('w71118583@'))
north=next(project(raw(r)) for r in R if record_id(r) and record_id(r).startswith('r16334990@'))
assert prior.SymmetricDifference(wold).GetArea()<0.01
assert wold.Intersection(north).GetArea()<0.01
river=poly_union([wold,north])
assert abs(river.GetArea()-wold.GetArea()-north.GetArea())<0.01
land=poly_union([project(raw(r)) for r in L if r.get('subtype')=='land'])
water=poly_union([project(raw(r)) for r in R if raw(r).GetDimension()==2])
all_land=land.Difference(water)
# Match actual prior land via multiple seed coordinates inside old mapped land.
banks=np.array(json.load((P/'verified-old/banks.json').open())['rows'])
# CP430 old map has south-positive Y. Overture/local DSM use north-positive Y.
banks[:,0]*=-1; banks=banks[np.argsort(banks[:,0])]
# Verify exact old bank crossings against the official way in north-positive coordinates.
prior_ring=np.array([nodes[n.attrib['ref']] for n in way.findall('nd')]);errs=[]
for y,w,e,*_ in banks:
 aa,bb=prior_ring[:-1],prior_ring[1:];m=((aa[:,1]<=y)&(y<bb[:,1]))|((bb[:,1]<=y)&(y<aa[:,1]));xx=aa[m,0]+(y-aa[m,1])/(bb[m,1]-aa[m,1])*(bb[m,0]-aa[m,0]);
 if len(xx)>=2:errs.extend([abs(xx.min()-w),abs(xx.max()-e)])
assert len(errs)>1500 and np.max(errs)<1e-5
print('Exact original bank north-positive transform',len(errs),'median',np.median(errs),'max',np.max(errs))
seeds=[]
for y in (1210,1250,1300,1330):
    east=np.interp(y,banks[:,0],banks[:,2])
    for x in (east+30,east+100,east+250):
        q=ogr.Geometry(ogr.wkbPoint);q.AddPoint_2D(x,y);seeds.append(q)
connected=[p.Clone() for p in polys(all_land) if any(p.Contains(s) for s in seeds)]
assert connected
region=poly_union(connected).Intersection(box(*EXT))
assert not region.IsEmpty()
ds=gdal.Open(str(P/'restore/map-reference/public-north/copernicus-dsm-30m.tif'))
z=ds.ReadAsArray().astype(float)
gt=ds.GetGeoTransform()
row,col=np.indices(z.shape)
lon=gt[0]+(col+.5)*gt[1];lat=gt[3]+(row+.5)*gt[5]
xx,yy=xy(lon,lat)
wm=rasterize([raw(r) for r in R if raw(r).GetDimension()==2],ds)
bm=rasterize([raw(r) for r in B],ds)
road_types={'residential','service','secondary','tertiary','primary','living_street','footway','pedestrian'}
rm=rasterize([raw(r) for r in D if r.get('class') in road_types or r.get('subclass') in road_types],ds)
core=distance_transform_edt(wm)>1.5
water_ref=float(np.median(z[core]))
gradient=np.hypot(*np.gradient(z))
safe=~bm & ~wm & (distance_transform_edt(~wm)>=1.5) & (distance_transform_edt(~rm)<=1) & (z>=.5) & (z<=14) & (gradient<=4)
# Limit candidates to the intended connected land and the 300 m supporting halo.
connected_union=poly_union(connected)
for r,c in np.argwhere(safe):
    q=ogr.Geometry(ogr.wkbPoint);q.AddPoint_2D(float(xx[r,c]),float(yy[r,c]))
    if not connected_union.Contains(q) or not (EXT[0]-300<=xx[r,c]<=EXT[2]+300 and EXT[1]-300<=yy[r,c]<=EXT[3]+300):
        safe[r,c]=False
hold=((row//3)+3*(col//3))%5==0
train=safe & ~hold; test=safe & hold
tree=cKDTree(np.c_[xx[train],yy[train]]); vals=z[train]
def pred(points):
    d,i=tree.query(points,k=min(16,len(vals)),distance_upper_bound=300)
    valid=np.isfinite(d); a=np.where(valid,vals[np.minimum(i,len(vals)-1)],np.nan)
    return np.nanmedian(a,axis=1),valid.sum(axis=1)
est,n=pred(np.c_[xx[test],yy[test]])
err=np.abs(est-z[test]); err=err[n>=3]
assert len(err)>50 and np.median(err)<2.5 and np.percentile(err,90)<5
# Triangles clipped to public polygon shoreline. No mesh beyond accepted support.
vertices=[];faces=[];lookup={};skipped=0
for y in np.arange(EXT[1],EXT[3],30):
    for x in np.arange(EXT[0],EXT[2],30):
        a,b=min(x+30,EXT[2]),min(y+30,EXT[3])
        for tri in ([(x,y),(a,y),(a,b)],[(x,y),(a,b),(x,b)]):
            cut=region.Intersection(polygon(tri))
            for p in polys(cut):
                if p.GetArea()<1e-6:continue
                if p.GetGeometryCount()!=1:skipped+=1;continue
                ring=p.GetGeometryRef(0);coords=[(round(ring.GetX(i),5),round(ring.GetY(i),5)) for i in range(ring.GetPointCount()-1)]
                if len(set(coords))<3:skipped+=1;continue
                e,n=pred(np.array(coords))
                if (n<3).any():skipped+=1;continue
                idx=[]
                signed=sum(coords[i][0]*coords[(i+1)%len(coords)][1]-coords[(i+1)%len(coords)][0]*coords[i][1] for i in range(len(coords)))
                if signed<0:
                    coords.reverse();e=e[::-1]
                for k,(x0,y0) in enumerate(coords):
                    key=(x0,y0)
                    if key not in lookup:
                        lookup[key]=len(vertices);vertices.append([x0,y0,float(e[k]-water_ref+WATER_Z)])
                    idx.append(lookup[key])
                faces.append(idx)
area=sum(abs(sum(vertices[face[i]][0]*vertices[face[(i+1)%len(face)]][1]-vertices[face[(i+1)%len(face)]][0]*vertices[face[i]][1] for i in range(len(face)))/2) for face in faces)
assert len(set(tuple(sorted(f)) for f in faces))==len(faces)
assert all(len(set(f))==len(f) for f in faces)
assert area<=region.GetArea()*1.000001
report=dict(old_bank_transform_samples=len(errs),old_bank_transform_median_m=float(np.median(errs)),old_bank_transform_max_m=float(np.max(errs)),source_plane_y_positive='geographic north; equals native Blender Y after legacy south-positive ring reflection',source_counts=dict(water=len(R),land=len(L),building=len(B),segment=len(D)),old_same_way_symmetric_difference_m2=prior.SymmetricDifference(wold).GetArea(),north_river_additional_m2=north.GetArea(),old_north_river_overlap_m2=wold.Intersection(north).GetArea(),land_region_m2=region.GetArea(),mesh_area_m2=area,water_core_cells=int(core.sum()),dsm_water_reference_m=water_ref,training_stable_cells=int(train.sum()),holdout_stable_cells=int(test.sum()),supported_held_cells=len(err),held_median_m=float(np.median(err)),held_p90_m=float(np.percentile(err,90)),vertices=len(vertices),faces=len(faces),skipped_fragments=skipped,native_z_quantiles_m=np.quantile(np.array(vertices)[:,2],[.1,.5,.9]).tolist(),notes="DSM surface, not surveyed bare earth; local road/vacant non-roof ground proxy; conditional CP1303 water datum; proposed only, no native scene validation.")
(P/'north-ground-source-candidate-corrected-private.json').write_text(json.dumps(dict(report=report,vertices=vertices,faces=faces,region_wkt=region.ExportToWkt()),separators=(',',':')))
(P/'north-ground-source-corrected-report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
