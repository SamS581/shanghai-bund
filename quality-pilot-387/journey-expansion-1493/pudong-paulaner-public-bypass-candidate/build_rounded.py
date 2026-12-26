"""Exact public-foot-supported OSM bypass of lower mapped pavilion overlaps.
No invented level transition, no actual access validation. Upper cycleway
foot=yes segregated=yes; two-lane envelope nominal widths/material/grade.
"""
from pathlib import Path
import numpy as np,json,math
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;BR=P/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
saved=__file__;__file__=str(BR/'build.py');exec(compile(src,'map_mesh_defs','exec'));__file__=saved;ROOT=Path(__file__).resolve().parent;P=ROOT.parent
MAT=[
 dict(name='candidate weathered asphalt cycling lane',rgb=[.25,.26,.255],roughness=.94),
 dict(name='candidate stone pedestrian side',rgb=[.51,.50,.47],roughness=.86),
 dict(name='candidate pale lane separator',rgb=[.64,.64,.60],roughness=.82),
 dict(name='dark structural base side',rgb=[.31,.30,.29],roughness=.92),
]
old=[('40779310','8920609778','1721498164'),('160074081','1721498164','1721498025'),('160074075','1721498025','1581175394')]
new=[('40779310','8920609778','893859979'),('160074083','893859979','893859981'),('160074091','893859981','1581175394')]
def extract(wid,fr,to):
 p,ids,tags=way(wid);i=ids.index(fr);j=ids.index(to)
 if i>j:p=p[::-1];ids=ids[::-1];i=ids.index(fr);j=ids.index(to)
 return p[i:j+1],ids[i:j+1],tags
def inside(q,p):
 x=q[:,0,None];z=q[:,1,None];xx=p[:,0];zz=p[:,1];return np.sum(((zz[:-1]>z)!=(zz[1:]>z))&(x<(xx[1:]-xx[:-1])*(z-zz[:-1])/(zz[1:]-zz[:-1]+1e-15)+xx[:-1]),axis=1)%2>0
def near(q,p):
 dd=np.diff(p,axis=0);f=np.clip(np.einsum('ijk,jk->ij',q[:,None]-p[:-1],dd)/np.maximum(np.sum(dd*dd,axis=1),1e-10),0,1);d=np.linalg.norm(q[:,None]-(p[:-1]+dd*f[...,None]),axis=-1)
 return d.min(1)
# Building polygons in the exact corridor including multipolygon outer ways.
build=[]
for w0 in R.findall('way'):
 tag={x.get('k'):x.get('v')for x in w0.findall('tag')};wid=w0.get('id')
 if 'building' not in tag and wid not in ['964405390','964405395','964405393','964405394']:continue
 p0=np.array([N[x.get('ref')]for x in w0.findall('nd')])
 if len(p0)<4:continue
 if (p0.max(0)<[545,195]).any() or (p0.min(0)>[820,465]).any():continue
 build.append((wid,p0))
parcel=[('729214969',way('729214969')[0]),('729214970',way('729214970')[0])]
bank=way('71118583')[0]
def audit(l):
 out=[];overall=0;allq=[];paths=[]
 for wid,fr,to in l:
  p,ids,t=extract(wid,fr,to);s0,q=sample(p,.10)
  obs=[];dmin=np.full(len(q),np.inf)
  for bid,b in build:
   m=inside(q,b);dmin=np.minimum(dmin,near(q,b))
   if m.any():obs.append(dict(osmWay=bid,insideSampleCount=int(m.sum()),stationStartM=float(overall+s0[m].min()),stationEndM=float(overall+s0[m].max())))
  # Way-level labels reflect only tagged evidence.
  out.append(dict(wayId=wid,fromNode=fr,toNode=to,tags=t,lengthM=float(s0[-1]),sampleCount=len(q),buildingInside=obs,minBuildingBoundaryDistanceM=float(dmin.min()),waterInsideSamples=int(inside(q,bank).sum())))
  overall+=s0[-1];allq.extend(q.tolist());paths.extend(p if not paths else p[1:])
 return dict(totalLengthM=overall,segments=out,allSampleCount=len(allq),totalBuildingOverlapSamples=sum(h['insideSampleCount']for x in out for h in x['buildingInside']),polylineXZ=np.array(paths).tolist())
oldrep=audit(old);newrep=audit(new)
assert newrep['totalBuildingOverlapSamples']==0
# Create only last segment, explicit foot=yes and segregated=yes. Its level is
# unknown; nearby flood-wall source 6.9m is used as an independent hypothesis.
# First 34.54m lower way + next 29.38m level connector deliberately unbuilt.
p,ids,t=extract(*new[-1]);s,rawq=sample(p,.45);q=smooth(rawq,65);n,_=perp(q)
# Nominal 4.6m combined envelope (cycle2.8m + foot1.7m + .1 divider);
# lane sides and widths unknown. OSM combined path axis assumed. Validate
# entire strip center± edges avoids map building/private/water.
left=-2.30;right=2.30;divL=.50;divR=.60
edges=np.r_[q+n*left,q+n*right,q]
L=q+n*left;R0=q+n*right
def cross(A,B):return A[:,0]*B[:,1]-A[:,1]*B[:,0]
orient=np.r_[cross(R0[:-1]-L[:-1],L[1:]-L[:-1]),cross(R0[1:]-R0[:-1],L[1:]-R0[:-1])]
assert np.max(orient)<-0.01,('cross-section local fold',np.max(orient))
DD=np.linalg.norm(q[:,None]-q[None,:],axis=-1);SD=np.abs(s[:,None]-s[None,:]);assert not ((DD<4.6)&(SD>6.)).any(), 'nonlocal offset overlap'
mind=np.inf
for bid,b in build+parcel:
 assert not inside(edges,b).any(),('candidate path enters mapped property',bid)
 mind=min(mind,float(near(edges,b).min()))
assert not inside(edges,bank).any()
# Geometrical clearance only; does not prove width or as-built side arrangement.
LOW=BASE-4.54+6.9
m=Mesh()
# Four top cross-section vertices + two bottom. Side material3.
cross=np.array([left,divL,divR,right]);top=q[:,None,:]+n[:,None,:]*cross[None,:,None];bottom=q[:,None,:]+n[:,None,:]*np.array([right,left])[None,:,None]
pts=np.concatenate([top,bottom],axis=1);height=np.r_[np.full(4,LOW),np.full(2,LOW-.16)];v=np.stack([pts[:,:,0],np.broadcast_to(height,(len(q),6)),pts[:,:,1]],axis=-1).reshape(-1,3)
faces=[(5,4,3,2,1,0)];mats=[3]
for i in range(len(q)-1):
 k=i*6
 for j in range(6):
  jj=(j+1)%6;faces.append((k+j,k+jj,k+jj+6,k+j+6));mats.append([0,2,1,3,3,3][j])
 k=(len(q)-1)*6
k=(len(q)-1)*6;faces.append(tuple(k+j for j in [5,0,1,2,3,4]));mats.append(3)
m.add(v,faces,mats,'upper explicit pedestrian/cycle greenway level hypothesis')
stats=m.save(ROOT/'upper-291m-segregated-greenway-rounded-level-hypothesis.npz')
# Actual downward triangle support across both strips and center separator.
A=np.load(ROOT/'upper-291m-segregated-greenway-rounded-level-hypothesis.npz');f=A['triangles'];V=A['vertices'];M=A['material_ids'];tri=V[f[M<3]];aa=tri[:,0][:,[0,2]];U=tri[:,1][:,[0,2]]-aa;VV=tri[:,2][:,[0,2]]-aa;det=U[:,0]*VV[:,1]-U[:,1]*VV[:,0];good=abs(det)>1e-8
aa=aa[good];U=U[good];VV=VV[good];det=det[good];tri=tri[good]
counts=[];errors=[]
for lat in [-1.8,-.8,.55,1.2,1.85]:
 qq=(q+n*lat)[1:-1];hit=0;err=[]
 for x in qq:
  D=x-aa;u=(D[:,0]*VV[:,1]-D[:,1]*VV[:,0])/det;v=(U[:,0]*D[:,1]-U[:,1]*D[:,0])/det;ok=(u>=-1e-5)&(v>=-1e-5)&(u+v<=1+1e-5)
  if ok.any():
   yy=tri[:,0,1]+u*(tri[:,1,1]-tri[:,0,1])+v*(tri[:,2,1]-tri[:,0,1]);hit+=1;err.append(float(np.min(np.abs(yy[ok]-LOW))))
 counts.append(hit);errors+=err
assert sum(counts)==(len(q)-2)*5 and max(errors)<.001,(counts,len(q),max(errors))
np.savez_compressed(ROOT/'upper-291m-greenway-rounded-centerline.npz',station=s,xz=q,Y=np.full(len(q),LOW),laneOffsetsM=cross)
# Derive whole-route replacement graph without mutating previous map contract.
prior=json.load(open(BR/'route-alternative-public.json'))['results'][0]
es=prior['edges'];start=next(i for i,e in enumerate(es)if e['fromNode']==old[0][1] and e['wayId']==old[0][0]);end=next(i for i,e in enumerate(es)if e['toNode']==old[-1][2] and e['wayId']==old[-1][0])+1
newedges=[]
for wid,fr,to in new:
 pp,nn,tt=extract(wid,fr,to)
 for a,b,p0,p1 in zip(nn[:-1],nn[1:],pp[:-1],pp[1:]):
  newedges.append(dict(wayId=wid,fromNode=a,toNode=b,lengthM=float(np.linalg.norm(p1-p0)),layer=tt.get('layer','0'),highway=tt.get('highway'),bridge=tt.get('bridge'),tunnel=tt.get('tunnel'),mapExplicitFootEvidence=(tt.get('highway')=='footway'or tt.get('foot')=='yes'),architectPublicUseEvidence=False,foot=tt.get('foot'),segregated=tt.get('segregated')))
assert all(a['toNode']==b['fromNode'] for a,b in zip(newedges,newedges[1:]))
es2=es[:start]+newedges+es[end:];assert all(a['toNode']==b['fromNode']for a,b in zip(es2,es2[1:]))
xyz=[N[es2[0]['fromNode']].tolist()]+[N[e['toNode']].tolist()for e in es2]
wholeLen=sum(e['lengthM']for e in es2)
out=dict(status='new source-mapped pedestrian-permitted alternate plan, unselected physical upper segment only',oldSubroute=oldrep,newSubroute=newrep,subrouteSavingsM=oldrep['totalLengthM']-newrep['totalLengthM'],oldFullRouteM=prior['mappedLengthM'],alternateFullRouteM=wholeLen,alternateFullRouteEdges=es2,alternateFullRoutePolylineXZ=xyz,
 upperCandidate=dict(wayId='160074091',foot='yes',segregated='yes',mappedLengthM=float(s[-1]),mesh=stats,nominalWidthM=4.6,nominalCyclingWidthM=2.8,nominalPedestrianWidthM=1.7,nominalDividerM=.1,assumedSceneY=LOW,gradeStatus='not surveyed; nearby floodwall design height hypothesis',minModeledEnvelopeBoundaryDistanceM=mind,meshSurfaceRaySamples=(len(q)-2)*5,meshSurfaceRayHits=sum(counts),maximumNumericalHeightErrorM=max(errors),laneSidesStatus='nominal, not mapped',maxSmoothedCenterlineDeviationM=float(np.max(np.linalg.norm(q-rawq,axis=1))),maxSignedSurfaceTriangleDoubleAreaM2=float(np.max(orient)),nonlocalCrossSectionOverlaps=0),materials=MAT,
 unresolvedConnector=dict(wayId='160074083',lengthM=newrep['segments'][1]['lengthM'],fromNode='893859979',toNode='893859981',startLayer='-1 via prior way',endLayer='0 candidate upper route',gradeStatus='unknown; no invented steps or ramp, no physical geometry'), sources=[
 {'url':'https://www.openstreetmap.org/way/40779310','license':'ODbL1.0; © OpenStreetMap contributors','claim':'mapped lower footway partial leg to exact shared node'},
 {'url':'https://www.openstreetmap.org/way/160074083','license':'ODbL1.0; © OpenStreetMap contributors','claim':'exact mapped footway connector between lower and upper nodes, vertical geometry unspecified'},
 {'url':'https://www.openstreetmap.org/way/160074091','license':'ODbL1.0; © OpenStreetMap contributors','claim':'named East Bank Greenway explicitly foot=yes segregated=yes'},
 {'url':'https://www.pudong.gov.cn/zwgk/cxjsgl-ljzjdzdgz/2023/201/312786.html','claim':'2023 district plan defines publicly accessible Lujiazui waterfront public space from shoreline to first municipal road; Fudu property maintenance for Dongchang–West Lujiazui section. Does not certify specific grade or actual corridor condition.'}
 ], limitations=['No physical grade or clearance survey. Lower-to-upper connector remains unbuilt; 291m upper surface is a nominal level hypothesis and not a confirmed real traversable scene.','Building overlap audit is horizontal OSM source polygons, not actual 3D clearance. No claim old lower route is inaccessible; it could pass under restaurant, but not verified.','Surface width/material/side arrangement unknown; candidate widths and materials are explicit geometry estimates. No shared scene changes.'])
(ROOT/'public-pavilion-bypass-rounded-public.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k in ['status','oldFullRouteM','alternateFullRouteM','subrouteSavingsM','upperCandidate','unresolvedConnector']},indent=2))
