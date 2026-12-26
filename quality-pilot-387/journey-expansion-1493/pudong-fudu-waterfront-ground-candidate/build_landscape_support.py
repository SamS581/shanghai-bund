"""Broad Fudu mapped public-corridor vegetation hypothesis from actual Sentinel
SCL class=4, source-land support. 2.5m cells merely tile the 10m source classes;
no tree positions, high resolution, surveyed elevations, or private access.
Unselected separate geometry; no shared scene edits.
"""
from pathlib import Path
import numpy as np,json,math
from PIL import Image
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;BR=P/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
saved=__file__;__file__=str(BR/'build.py');exec(compile(src,'bridge_map_mesh_defs','exec'));__file__=saved;ROOT=Path(__file__).resolve().parent;P=ROOT.parent
R0=json.load(open(ROOT/'fudu-waterfront-ground-public.json'));MAT=R0['materials'];LOW=R0['sourceDatums']['candidateLowestPlatformY'];HIGH=R0['sourceDatums']['candidateUpperY']
# Read only existing Sentinel imagery and masks, 2026-11-30 10m.
E=P/'elevated-city-1506';sm=json.load(open(E/'sentinel-1507-public.json'));rgb=np.array(Image.open(E/'sentinel-city-tci-1507.png'));scl=np.array(Image.open(E/'sentinel-city-scl-1507.png'));spt=np.array(Image.open(E/'sentinel-land-support-1511.png'))
H,W=scl.shape;xmin,ymin,xmax,ymax=sm['boundsWGS84']
def pixel(q):
 q=np.asarray(q);lon=O['lon']+q[...,0]/O['metersPerDegLon'];lat=O['lat']-q[...,1]/O['metersPerDegLat']
 return np.stack([np.floor((lon-xmin)/(xmax-xmin)*W).astype(int),np.floor((ymax-lat)/(ymax-ymin)*H).astype(int)],axis=-1)
def inside(q,p):
 q=np.asarray(q);xx=p[:,0];zz=p[:,1];a=q[...,0,None];c=q[...,1,None]
 return (np.sum(((zz>c)!=(np.roll(zz,-1)>c))&(a<(np.roll(xx,-1)-xx)*(c-zz)/(np.roll(zz,-1)-zz+1e-17)+xx),axis=-1)%2).astype(bool)
def area(p):return .5*abs(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))
def at(s,p,t):return np.column_stack([np.interp(s,t,p[:,i])for i in [0,1]])
def proj(q,p,t):
 d=np.diff(p,axis=0);den=np.sum(d*d,axis=1);f=np.clip(np.sum((q-p[:-1])*d,axis=1)/np.maximum(den,1e-12),0,1);v=p[:-1]+d*f[:,None];dist=np.linalg.norm(v-q,axis=1);i=np.argmin(dist)
 return v[i],float(dist[i]),float(t[i]+f[i]*(t[i+1]-t[i]))
d=np.load(ROOT/'lower-platform-navigation-samples.npz');raw=d['sourceRouteXZ'];rs=d['sourceRouteStation'];bank,_,_=way('71118583');cy,_,_=way('495006336');cs=cumulative(cy)
pl,_,_=way('964420093')
# Explicitly avoid both named private residential parcels, observed structures,
# any mapped water, actual asphalt plaza, and mapped footway mesh boundaries.
private=[way('729214969')[0],way('729214970')[0]]
buildings=[]
for w0 in R.findall('way'):
 tags={x.get('k'):x.get('v')for x in w0.findall('tag')};wid=w0.get('id')
 if 'building' not in tags and wid not in ['964405390','964405395','964405393','964405394']:continue
 p=np.array([N[q.get('ref')]for q in w0.findall('nd')]);
 if len(p)<4:continue
 c=p.mean(0)
 if 740<c[0]<1130 and 380<c[1]<740:buildings.append(p)
blocked=[pl]+private+buildings
blockb=np.array([[p.min(0),p.max(0)]for p in blocked])
mesh=Mesh();selected=[];rejected=dict(water=0,parcelStructureOrPlaza=0,sourceUnsupportedOrNonVeg=0,badCellGeometry=0)
source_ids=set();areas=[];allcount=0;potentialArea=0.
# Source first-person planner's sloped green corridor conceptual profile:
# low waterside level, gently rise into landward crest. No actual station grade.
# Width/connections derived from actual mapped path/cycleway separation.
for idx,r in enumerate(R0['disconnectedIntervals']):
 lo,hi=r['mappedStationRangeM'];s=np.linspace(lo,hi,math.ceil((hi-lo)/2.5)+1)
 q=at(s,raw,rs);q=smooth(q,1)
 cv=np.array([proj(i,cy,cs)[0]for i in q]);dist=np.linalg.norm(cv-q,axis=1)
 if dist.min()<25 or dist.max()>80:continue
 nn=(cv-q)/dist[:,None]
 l=q+1.75*nn # leave lower stone edge clear
 rr=cv-1.65*nn # leave asphalt cycle corridor clear
 width=np.linalg.norm(rr-l,axis=1);ncols=math.ceil(np.median(width)/2.5)
 for j in range(len(s)-1):
  for k in range(ncols):
   f0=k/ncols;f1=(k+1)/ncols
   P0=np.array([l[j]+(rr[j]-l[j])*f0,l[j+1]+(rr[j+1]-l[j+1])*f0,l[j+1]+(rr[j+1]-l[j+1])*f1,l[j]+(rr[j]-l[j])*f1])
   C=P0.mean(0);qtest=np.r_[P0,C[None,:]];ar=area(P0);allcount+=1;potentialArea+=ar
   if ar<.05:rejected['badCellGeometry']+=1;continue
   if inside(qtest,bank).any():rejected['water']+=1;continue
   # Check polygon overlap with corners and polygon vertices in cell. Geometry
   # is conservative enough here (strict bbox precheck, no source claim).
   mn=P0.min(0);mx=P0.max(0);which=np.flatnonzero(np.all((blockb[:,1]>=mn)&(blockb[:,0]<=mx),axis=1))
   hit=False
   for i in which:
    if inside(qtest,blocked[i]).any() or inside(blocked[i],P0).any():hit=True;break
   if hit:rejected['parcelStructureOrPlaza']+=1;continue
   px=pixel(qtest);x,z=px[:,0],px[:,1]
   if not np.all((scl[z,x]==4)&(spt[z,x]==255)):
    rejected['sourceUnsupportedOrNonVeg']+=1;continue
   # Broad 10m source classification (not color from image or exact turf).
   # Map slope hypothesis raised toward urban side; smooth nonlinear monotone.
   ff=np.array([f0,f0,f1,f1]);hh=LOW+(HIGH-LOW)*(ff*ff*(3-2*ff))
   V=np.array([[x,y,z]for (x,z),y in zip(P0,hh-.12)]+[[x,y,z]for (x,z),y in zip(P0,hh)])
   mesh.add(V,[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)],[12,11,12,12,12,12],f'Sentinel-supported broad vegetated slope cell {idx+1}-{j}-{k}')
   source_ids.update(map(tuple,px.tolist()));areas.append(ar);selected.append(dict(xz=P0.tolist(),candidateTopY=hh.tolist(),sourcePixels=px.tolist(),areaM2=ar,routeStationRangeM=[float(s[j]),float(s[j+1])]))
assert len(selected)>0,('no strictly supported vegetation',allcount,rejected)
stats=mesh.save(ROOT/'sentinel-supported-greenbelt-slope-unselected.npz')
out=dict(status='unselected broad landscape cover candidate; surface grade uncertain, vegetation presence only',sources=[dict(sentinelItem=sm['sourceItemId'],sourceDateUTC=sm['sourceDateUTC'],resolutionM=10,attribution=sm['attribution'],license=sm['license'],classification='strict SCL class 4 vegetation, original land support mask 255; all cell corners plus center must qualify'),dict(url='https://k.sina.cn/article_5044281310_12ca99fde020018oa4.html',claim='planner describes riverfront sloping greenbelt concealing ~7m floodwall'),dict(url='https://www.shobserver.cn/wxShare/html/234012.htm',claim='developer describes average 50–80m wide designed riverside green landscape')],totalCandidateCellCount=allcount,potentialStripAreaM2=float(potentialArea),selectedCellCount=len(selected),selectedSourcePixelCount=len(source_ids),selectedSourceSupportedCoverAreaM2=float(sum(areas)),rejectionCounts=rejected,mesh=stats,cells=selected,limitations=['Individual grass versus trees cannot be inferred from source, output only broad vegetation material. 2.5m mesh cells merely tile 10m classified source footprint; not source detail.','Actual terrain height profile unknown; smooth 4.2m to 6.9m design-datum hypothetical slope, not surveying. No path joining or vegetation barriers claimed.','Leaves all unsupported cells and exact mapped asphalt plaza/private parcels/known building polygons absent. Renderer should not fill holes by guessing. No image pixels embedded.','No Blender or integrated renders; separate optional candidate.'])
(ROOT/'sentinel-supported-greenbelt-public.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['cells','sources']},indent=2))
