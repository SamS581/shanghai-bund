"""Source-conditioned elevated city context. Overture actual footprints,
CNBH estimated heights, preserve existing detailed buildings by overlap.
Far actual oriented footprint rectangles; no photo billboards. Ground
datum and roads approximate, not a verified navigable scene.
"""
import json,numpy as np
from pathlib import Path
import pyarrow.parquet as pq, shapely
from shapely.geometry import box
from shapely.strtree import STRtree
from PIL import Image
p=Path('quality-pilot-387/journey-expansion-1493/elevated-city-1506');G=json.load(open(p.parent/'journey-map-plan-1493-public.json'));o=G['originWGS84'];sx=o['metersPerDegLon'];sz=o['metersPerDegLat'];lon0=o['lon'];lat0=o['lat'];bounds=(121.42,31.18,121.57,31.30)
def local(g):return shapely.transform(g,lambda a:np.column_stack(((a[:,0]-lon0)*sx,(lat0-a[:,1])*sz)),include_z=False)
D=pq.read_table(p/'city-building-height-1509.parquet');GG=local(shapely.make_valid(shapely.from_wkb(np.array(D['geometry'].to_pylist(),dtype=object),on_invalid='ignore')));h=np.array(D['candidate_height_m'].to_pylist(),'f4');methods=D['height_method'].to_pylist();cent=shapely.point_on_surface(GG);cx=shapely.get_x(cent);cz=shapely.get_y(cent);area=shapely.area(GG)
audit=json.load(open(p/'existing-city-1508-private.json'));old=[x for x in audit['buildingObjects']if x['visible']and (x['boundsXZ'][2]-x['boundsXZ'][0])>1 and (x['boundsXZ'][3]-x['boundsXZ'][1])>1];oldG=np.array([box(*x['boundsXZ'])for x in old],dtype=object);tree=STRtree(oldG);pair=tree.query(GG,predicate='intersects');skip=np.zeros(len(GG),bool)
if pair.size:
 ia,ib=pair;ratio=shapely.area(shapely.intersection(GG[ia],oldG[ib]))/np.maximum(area[ia],1e-6);skip[np.unique(ia[ratio>.66])]=True
pearl=np.array([883.4889083593732,-251.6992518569958]);shanghai=np.array(G['anchors']['shanghai_tower_center']['localXZ']);d0=np.hypot(cx-pearl[0],cz-pearl[1]);d1=np.hypot(cx-shanghai[0],cz-shanghai[1]);skip|=(d0<60)|(d1<70)
valid=~shapely.is_missing(GG)&~shapely.is_empty(GG)&np.isfinite(cx)&np.isfinite(cz)&(area>3)&(h>=2)&~skip;dist=np.minimum(d0,d1);near=valid&(dist<1100);far=valid&~near;geo0=GG.copy();geo0[near]=shapely.simplify(GG[near],.65,preserve_topology=True);geo0[far]=shapely.minimum_rotated_rectangle(GG[far])
sat=p/'sentinel-city-tci-1507.png';roofPalette=np.array([[.30,.30,.28],[.46,.45,.40],[.61,.60,.56],[.27,.35,.37],[.43,.30,.26],[.55,.40,.32],[.31,.38,.30],[.63,.65,.66],[.23,.25,.27],[.49,.48,.51]],'f4')
if sat.exists():
 I=np.asarray(Image.open(sat).convert('RGB'),'f4')/255;H,W=I.shape[:2];lon=np.asarray(D['representative_lon'].to_pylist());lat=np.asarray(D['representative_lat'].to_pylist());u=np.clip(((lon-bounds[0])/(bounds[2]-bounds[0])*W).astype(int),0,W-1);v=np.clip(((bounds[3]-lat)/(bounds[3]-bounds[1])*H).astype(int),0,H-1);C=I[v,u];roofIndex=np.argmin(np.linalg.norm(C[:,None,:]-roofPalette[None,:,:],axis=2),axis=1)
else:roofIndex=(np.arange(len(GG))*2654435761%len(roofPalette)).astype('i4')
V=[];F=[];M=[];base=-3.4;count=0;methodCount={};nearCount=0;farCount=0
def add(v,f,m):
 k=len(V);V.extend(v);F.extend([[k+i for i in z]for z in f]);M.extend(m)
def polys(g):
 if g is None:return []
 if g.geom_type=='Polygon':return [g]
 if g.geom_type in ('MultiPolygon','GeometryCollection'):return [p for q in g.geoms for p in polys(q)]
 return []
def building(g,hi,pal):
 g=shapely.orient_polygons(g,exterior_cw=False);verts=[];faces=[];mats=[]
 for ring in [g.exterior,*g.interiors]:
  a=np.array(ring.coords)[:-1,:2];n=len(a)
  if n<3:continue
  b=len(verts);verts.extend([[x,base,z]for x,z in a]);verts.extend([[x,base+hi,z]for x,z in a]);
  for i in range(n):
   j=(i+1)%n;faces.extend([[b+i,b+j,b+n+j],[b+i,b+n+j,b+n+i]]);mats.extend([pal,pal])
 if len(g.exterior.coords)==5 and not g.interiors:
  a=np.asarray(g.exterior.coords)[:-1,:2];b=len(verts);verts.extend([[x,base+hi,z]for x,z in a]);faces.extend([[b,b+2,b+1],[b,b+3,b+2]]);mats.extend([len(roofPalette)+pal]*2)
 else:
  for tr in shapely.constrained_delaunay_triangles(g).geoms:
   a=np.asarray(tr.exterior.coords)[:3,:2];b=len(verts);verts.extend([[x,base+hi,z]for x,z in a]);faces.append([b,b+2,b+1]);mats.append(len(roofPalette)+pal)
 if faces:add(verts,faces,mats);return True
 return False
for i in np.flatnonzero(valid):
 ok=False
 for g in polys(geo0[i]):
  if g.area>2 and building(g,float(h[i]),int(roofIndex[i])):ok=True
 if ok:count+=1;methodCount[methods[i]]=methodCount.get(methods[i],0)+1;nearCount+=int(near[i]);farCount+=int(far[i])
 if count and count%20000==0:print('mesh buildings',count,'triangles',len(F),flush=True)
Vs=np.asarray(V,'f4');Fs=np.asarray(F,'i4');Ms=np.asarray(M,'i2');np.savez_compressed(p/'elevated-buildings-1510-mesh.npz',V=Vs,F=Fs,M=Ms,roofPaletteSRGB=roofPalette)
# River and water polygons exclude land; ground below detailed old promenade.
waterD=pq.read_table(p/'water-20261216.parquet',columns=['geometry']);WG=local(shapely.make_valid(shapely.from_wkb(np.array(waterD['geometry'].to_pylist(),dtype=object),on_invalid='ignore')));lo=local(box(*bounds));WG=shapely.intersection(WG,lo);water=shapely.union_all([g for q in WG for g in polys(q) if g.area>1]);land=lo.difference(water);VT=[];FT=[];MT=[]
def flat_tri(g,y,slot):
 for p0 in polys(g):
  for t in shapely.constrained_delaunay_triangles(p0).geoms:
   a=np.asarray(t.exterior.coords)[:3,:2];i=len(VT);VT.extend([[x,y,z]for x,z in a]);FT.append([i,i+2,i+1]);MT.append(slot)
flat_tri(land,-3.43,0);flat_tri(water,-5.56,1)
L=pq.read_table(p/'land_use-20261216.parquet');LG=local(shapely.make_valid(shapely.from_wkb(np.array(L['geometry'].to_pylist(),dtype=object),on_invalid='ignore')));classes=L['class'].to_pylist() if 'class'in L.column_names else ['']*len(L);sub=L['subtype'].to_pylist()if 'subtype'in L.column_names else ['']*len(L);parks=[]
for g,c,s in zip(LG,classes,sub):
 if (c or '')in ('park','garden','recreation_ground','grass','forest','village_green')or (s or '')in ('park','garden','grass','forest'):
  parks.extend(polys(shapely.intersection(g,land)))
if parks:flat_tri(shapely.union_all(parks),-3.415,2)
roads=pq.read_table(p/'segment-20261216.parquet');RG=local(shapely.make_valid(shapely.from_wkb(np.array(roads['geometry'].to_pylist(),dtype=object),on_invalid='ignore')));C=roads['class'].to_pylist();S=roads['subtype'].to_pylist()if 'subtype'in roads.column_names else ['']*len(roads);groups={3:[],4:[]}
for g,c,s0 in zip(RG,C,S):
 if g.geom_type not in ('LineString','MultiLineString'):continue
 if s0 not in ('road',None) or c in ('motorway','trunk','rail','ferry'):continue
 if c in ('footway','path','pedestrian','steps','cycleway'):width=2.;slot=4
 elif c in ('primary','secondary','tertiary','residential','service','unclassified','living_street','road'):width={'primary':14,'secondary':10,'tertiary':8,'residential':6,'service':4}.get(c,5);slot=3
 else:continue
 a=shapely.intersection(g.buffer(width/2,quad_segs=2),land);groups[slot].extend(polys(a))
for slot,ps in groups.items():
 if ps:flat_tri(shapely.union_all(ps),-3.40+(slot-3)*.002,slot)
np.savez_compressed(p/'elevated-terrain-1510-mesh.npz',V=np.asarray(VT,'f4'),F=np.asarray(FT,'i4'),M=np.asarray(MT,'i2'))
rep={'sourceFootprints':len(GG),'preservedExistingContextObjects':len(old),'skipOverlappingOrProtectedFootprints':int(skip.sum()),'newBuildings':count,'newNearDetailedFootprints':nearCount,'newFarSimplifiedFootprints':farCount,'newHeightMethodCounts':methodCount,'newBuildingVertices':len(Vs),'newBuildingTriangles':len(Fs),'landAreaM2':float(land.area),'waterAreaM2':float(water.area),'terrainTriangles':len(FT),'parkMappedPolygons':len(parks),'inferredWidthRoadBufferedPolygons':sum(len(a)for a in groups.values()),'groundDatumY':-3.43,'waterDatumY':-5.56,'roofColorsFromSentinelIfAvailable':sat.exists(),'sources':['Overture Maps 2026-12-16.0 ODbL1.0','CNBH-10m 2020 CC BY4.0; Wu DOI10.5281/zenodo.7064268','If available, Sentinel-2 2026 visual RGB approximate distant roof material context'], 'limits':'Actual geographic footprint/water context geometry, tagged/raster/inferred building heights, far simplified oriented rectangles. Ground elevation and road widths inferred, not surveyed terrain or verified walking graph. No exact façade or photoreal claim; actual elevated render required.'}
(p/'city-mesh-1510-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
