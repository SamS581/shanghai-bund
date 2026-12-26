"""Scoped unidentified visual slab footprint diagnostic (not an object identity).
Exact Overture source WKB ring, camera plan-ray intersections, no image pixels.
"""
from pathlib import Path
import struct,json,numpy as np,pyarrow.parquet as pq
from PIL import Image
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];S=np.array([o['metersPerDegLon'],-o['metersPerDegLat']]);origin=np.array([o['lon'],o['lat']]);E=P/'elevated-city-1506'
ID='23eb4ba8-fa08-4dc6-8f2b-b469717ab83a';t=pq.read_table(E/'city-building-height-1509.parquet',filters=[('id','=',ID)]);assert len(t)==1;row=t.to_pylist()[0];buf=row['geometry'];assert buf[0]==1 and struct.unpack_from('<I',buf,1)[0]==3 and struct.unpack_from('<I',buf,5)[0]==1
count=struct.unpack_from('<I',buf,9)[0];r=np.frombuffer(buf,dtype='<f8',count=count*2,offset=13).reshape(count,2);world=(r-origin)*S;assert np.allclose(world[0],world[-1])
U0=np.load(P/'pudong-paulaner-public-bypass-candidate/upper-291m-greenway-rounded-centerline.npz');U=U0['xz'];st=U0['station'];i=40;C=U[i];dv=U[i+20]-C;fw=np.r_[dv[0],-.12*np.linalg.norm(dv),dv[1]];fw/=np.linalg.norm(fw);rt=np.cross(fw,[0,1,0]);rt/=np.linalg.norm(rt)
def project(q,v):
 d=(fw+rt*(q-384)/(23*768/36))[[0,2]];d/=np.linalg.norm(d);e=np.diff(v,axis=0);D=v[:-1]-C;den=d[0]*e[:,1]-d[1]*e[:,0];good=abs(den)>1e-8
 dist=(D[:,0]*e[:,1]-D[:,1]*e[:,0])/np.where(good,den,1);h=(D[:,0]*d[1]-D[:,1]*d[0])/np.where(good,den,1);m=(dist>0)&(h>=0)&(h<=1)&good
 return float(dist[m].min())if m.any()else None
rays=[dict(pixelX=x,planDistanceM=project(x,world))for x in range(220,360,5)]
sm=json.load(open(E/'sentinel-1507-public.json'));scl=np.array(Image.open(E/'sentinel-city-scl-1507.png'));H,W=scl.shape;lo,la,hi,ha=sm['boundsWGS84'];center=world[:-1].mean(0);q=np.r_[world[:-1],center[None,:]];ll=q/S+origin;x=((ll[:,0]-lo)/(hi-lo)*W).astype(int);z=((ha-ll[:,1])/(ha-la)*H).astype(int)
# Camera recommendation: same path and eye height, turn toward mapped cafe
cafe=json.load(open(ROOT/'mapped-glass-cafe-public.json'));p=np.array(cafe['exactFootprintXZ']);c=p.mean(0);views=[]
for i in [165,250,255,340]:
 C2=U[i];d0=c-C2
 if i==165:
  d0=U[i+20]-C2;f0=np.r_[d0[0],-.12*np.linalg.norm(d0),d0[1]]
 else:f0=np.r_[d0[0],-.055*np.linalg.norm(d0),d0[1]]
 f0/=np.linalg.norm(f0);rt0=np.cross(f0,[0,1,0]);rt0/=np.linalg.norm(rt0);up=np.cross(rt0,f0)
 V=np.array([[x,y,z]for y in [cafe['candidateBaseY'],cafe['candidateBaseY']+cafe['candidateRidgeHeightM']]for x,z in p])-np.r_[C2[0],.58,C2[1]];den=V@f0
 assert (den>.1).all();xx=384+(23*768/36)*(V@rt0)/den;yy=216-(23*768/36)*(V@up)/den
 views.append(dict(index=i,stationM=float(st[i]),cameraXYZ=[float(C2[0]),.58,float(C2[1])],forwardXYZ=f0.tolist(),lensMM=23,resolution=[768,432],distanceToCafeCenterM=float(np.linalg.norm(c-C2)),approxProjectedBoundsPx=[float(xx.min()),float(yy.min()),float(xx.max()),float(yy.max())],viewType='walking forward' if i==165 else 'turn toward cafe'))
out=dict(status='unidentified source footprint; scoped hide-only candidate diagnostic, NOT correction of real building identity',overtureBuildingID=ID,exactWorldRingXZ=world.tolist(),exactWGS84RingLonLat=r.tolist(),sourceFootprintAreaM2=row['footprint_area_m2_approx'],oldCNBHHeightM=row['candidate_height_m'],sourceRecords=row['sources'],names=row['names'],classValue=row['class'],heightValue=row['height'],numFloors=row['num_floors'],oldHeightMethod=row['height_method'],actual1620CameraXYZ=[float(C[0]),.58,float(C[1])],actual1620PlanRayHits=rays,sourceSatelliteContext=dict(sourceItemId=sm['sourceItemId'],sourceDateUTC=sm['sourceDateUTC'],resolutionM=10,vertexAndCenterSourcePixels=np.stack([x,z],axis=1).tolist(),sceneClassValues=scl[z,x].tolist(),limits='Tiny 35.5m² footprint smaller than one 10m pixel. Mixed vegetation/nonvegetation classification cannot prove height or structure identity.'),recommendedCafeViews=views,limitations=['Footprint source East Asian buildings CC BY4, no OSM counterpart or verified object identity. CNBH 22.8m is estimated and uncorroborated, not proven false; hide-only test is diagnostic.','Plan intersections are not actual renderer object hits. Exact suspect footprint may be replaced only after visual/source evidence; no invented kiosk or landmark.'])
(ROOT/'actual1620-unidentified-slab-and-cafe-views-public.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k in ['exactWorldRingXZ','sourceRecords','recommendedCafeViews']},indent=2))
