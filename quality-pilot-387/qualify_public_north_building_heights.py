"""Conservative measured-map footprint / modeled-height support. No native overlay yet."""
import json, math, glob, collections
from pathlib import Path
from osgeo import gdal,ogr,osr
import numpy as np
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parent
O=(121.48613,31.2397)
S=(111320*math.cos(math.radians(O[1])),111125)
def xy(lon,lat):return ((lon-O[0])*S[0],(lat-O[1])*S[1])
def rect(x0,y0,x1,y1):
    r=ogr.Geometry(ogr.wkbLinearRing)
    for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)]:r.AddPoint_2D(float(x),float(y))
    p=ogr.Geometry(ogr.wkbPolygon);p.AddGeometry(r);return p
def project(g):
    d=json.loads(g.ExportToJson())
    def cv(v):return xy(*v[:2]) if isinstance(v[0],(int,float)) else [cv(u) for u in v]
    d['coordinates']=cv(d['coordinates'])
    return ogr.CreateGeometryFromJson(json.dumps(d))
def srs(epsg):
    s=osr.SpatialReference();s.ImportFromEPSG(epsg);s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER);return s
trans=osr.CoordinateTransformation(srs(4326),srs(32651))
cnbh=gdal.Open(str(P/'cnbh-north-10m.tif'))
dsm=gdal.Open(str(P/'restore/map-reference/public-north/copernicus-dsm-30m.tif'))
def raster(ds):
    a=ds.ReadAsArray(); gt=ds.GetGeoTransform();return a,gt
C,CG=raster(cnbh);D,DG=raster(dsm)
ground=json.load(open(P/'north-ground-source-candidate-private.json'))
region=ogr.CreateGeometryFromWkt(ground['region_wkt'])
vertices=np.array(ground['vertices']); tree=cKDTree(vertices[:,:2])
# Cell-area gate: only interior cells substantially covered by an actual footprint.
def interiors(g,a,gt,coverage=.80,valid_positive=False):
    x0,x1,y0,y1=g.GetEnvelope();xs=gt[1];ys=-gt[5]
    cols=range(max(0,int((x0-gt[0])/xs)),min(a.shape[1],math.ceil((x1-gt[0])/xs)))
    rows=range(max(0,int((gt[3]-y1)/ys)),min(a.shape[0],math.ceil((gt[3]-y0)/ys)))
    out=[]
    for r in rows:
        for c in cols:
            v=float(a[r,c])
            if not math.isfinite(v) or (valid_positive and v<=0):continue
            x=gt[0]+c*xs;y=gt[3]-r*ys
            cell=rect(x,y-ys,x+xs,y)
            if cell.Intersection(g).GetArea()>=coverage*xs*ys:out.append(v)
    return out
source=[r for f in sorted(P.glob('overture-building-*-public-wkb.json')) for r in json.load(f.open())['features']]
stats=collections.Counter();qualified=[];candidate_objs=[];overlap_observations=[]
for r in source:
    gs=ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry']))
    if gs.GetGeometryName()!='POLYGON' or not gs.IsValid() or gs.GetGeometryCount()!=1:
        stats['complex_or_invalid']+=1;continue
    g=project(gs)
    area=g.GetArea()
    if area<20 or not region.Intersects(g):
        stats['outside_or_tiny']+=1;continue
    cover=g.Intersection(region).GetArea()/area
    if cover<.98:stats['region_edge']+=1;continue
    stats['eligible_region_footprint']+=1
    ctr=g.Centroid(); x,y=ctr.GetX(),ctr.GetY()
    ring=g.GetGeometryRef(0);pts=np.array([[ring.GetX(k),ring.GetY(k)] for k in range(ring.GetPointCount()-1)])
    q=np.vstack([pts,[x,y]])
    dist,idx=tree.query(q)
    levels=vertices[idx,2]
    if dist.max()>45 or np.ptp(levels)>4:
        stats['unsupported_ground']+=1;continue
    base=float(np.min(levels)) # conservative grounded base, not exact elevation
    gu=gs.Clone();gu.Transform(trans)
    cs=interiors(gu,C,CG,coverage=.8,valid_positive=True)
    ds=interiors(gs,D,DG,coverage=.8)
    c=float(np.median(cs)) if len(cs)>=3 else None
    iqr=float(np.ptp(np.quantile(cs,[.25,.75]))) if len(cs)>=3 else None
    d=float(np.median(ds)-(np.median(levels)+7.3034)) if ds else None
    tagged=r.get('height'); floors=r.get('num_floors')
    if c is not None and d is not None and iqr<=max(5,.25*c):
        overlap_observations.append(dict(id=r['id'],centroid=[x,y],cn=c,ds=d,cn_cells=len(cs),ds_cells=len(ds),iqr=iqr,tag=tagged,floors=floors))
    # Native visible coverage remains to qualify. Do not infer arbitrary levels alone.
    method=None; h=None
    if tagged is not None and 2<=tagged<=300:
        if c is not None and abs(tagged-c)>max(12,.45*tagged):stats['tag_cnbh_conflict']+=1;continue
        if d is not None and abs(tagged-d)>max(12,.45*tagged):stats['tag_dsm_conflict']+=1;continue
        h=float(tagged);method='explicit_map_height'
    elif c is not None and iqr<=max(5,.25*c) and 5<=c<=60:
        if floors and abs(c-3.2*floors)>max(10,.45*c):stats['floors_cnbh_conflict']+=1;continue
        if d is not None and abs(c-d)>max(9,.45*c):stats['cnbh_dsm_conflict']+=1;continue
        h=c;method='cnbh_interior_median+DSM' if d is not None else 'cnbh_interior_median'
    else:
        stats['insufficient_height_support']+=1;continue
    if not h:continue
    # Keep genuine broad coherent context rather than subpixel distant scatter.
    distance=math.hypot(x,y)
    if math.atan2(max(h,0),distance)<math.radians(.15):stats['too_small_apparent_height']+=1;continue
    # Source layer, license, height uncertainty, no actual source texture.
    src=r['sources']; osm=any('OpenStreetMap' in s.get('dataset','') for s in src)
    signed=sum(pts[i,0]*pts[(i+1)%len(pts),1]-pts[(i+1)%len(pts),0]*pts[i,1] for i in range(len(pts)))
    if signed<0:pts=pts[::-1]
    out=dict(id=r['id'],ring=pts.tolist(),centroid=[x,y],base_z=base,height=h,method=method,footprint_area=area,cnbh_cells=len(cs),cnbh_iqr=iqr,cnbh_height=c,dsm_cells=len(ds),dsm_relative_height=d,tag_height=tagged,tag_floors=floors,source=src,proposed_height_angle_deg=math.degrees(math.atan2(h,distance)),base_spread_m=float(np.ptp(levels)))
    candidate_objs.append((out,g.Clone(),osm))
# Reject deeply overlapping footprint duplicates using spatial bins, prioritize tagged source height / OSM provenance.
grid={}
candidate_objs.sort(key=lambda t:(t[0]['method']!='explicit_map_height',not t[2],-t[0]['footprint_area']))
for out,g,osm in candidate_objs:
    x0,x1,y0,y1=g.GetEnvelope();bins=[(i,j) for i in range(int(x0//100),int(x1//100)+1) for j in range(int(y0//100),int(y1//100)+1)]
    others={i for b in bins for i in grid.get(b,[])}
    duplicate=False
    for i in others:
        prev,pg=qualified[i]
        if g.Intersects(pg) and g.Intersection(pg).GetArea()/min(g.GetArea(),pg.GetArea())>.10:
            duplicate=True;break
    if duplicate:stats['overlap_rejected']+=1;continue
    i=len(qualified);qualified.append((out,g))
    for b in bins:grid.setdefault(b,[]).append(i)
data=[o for o,_ in qualified]
methods=collections.Counter(o['method'] for o in data)
overlap_delta=np.array([o['cn']-o['ds'] for o in overlap_observations])
assert len(overlap_delta)>=30
# Record cross-product disagreement; no empirical correction fitted to the same evaluation.
selected=[o for o in data if o['method']=='explicit_map_height' or o['method']=='cnbh_interior_median+DSM']
report=dict(overlap_comparable_footprints=len(overlap_delta),cross_product_bias_m=float(np.median(overlap_delta)),cross_product_absolute_median_m=float(np.median(abs(overlap_delta))),cross_product_absolute_p90_m=float(np.percentile(abs(overlap_delta),90)),cross_product_agreement_count=sum(abs(o['cn']-o['ds'])<=max(9,.45*o['cn']) for o in overlap_observations),conservative_selected_count=len(selected),conservative_selected_area_m2=sum(o['footprint_area'] for o in selected),total_source_features=len(source),gate_counts=dict(stats),qualified=len(data),methods=dict(methods),footprint_area_m2=sum(o['footprint_area'] for o in data),height_quantiles_m=np.quantile([o['height'] for o in data],[0,.1,.5,.9,1]).tolist(),angle_quantiles_deg=np.quantile([o['proposed_height_angle_deg'] for o in data],[0,.1,.5,.9,1]).tolist(),explicit_height_count=sum(o['tag_height'] is not None for o in data),regional_height_estimate_only=True,notes="CNBH10m modeled 2020 building heights (Wu CC BY 4), min 3 cells with at least 80% footprint coverage, IQR bound; DSM independent coarse relative surface check where interior pixels exist. Floors only cross-check, not arbitrarily extruded. Native occlusion/overlap and actuals not yet evaluated.")
(P/'north-building-height-candidate-private.json').write_text(json.dumps(dict(report=report,buildings=data,conservatively_selected=selected,overlap_observations=overlap_observations),separators=(',',':')))
(P/'north-building-height-report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
