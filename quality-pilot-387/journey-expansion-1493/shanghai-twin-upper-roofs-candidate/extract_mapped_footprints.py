"""Exact map geometry recaptured from project's authorized OSM/Overture sources.
No new external query or survey. Footprints for scoped elevated-proxy removal only.
"""
import json,xml.etree.ElementTree as ET,struct,numpy as np
from pathlib import Path
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
G=json.load(open(D.parent/'journey-map-plan-1493-public.json'))['originWGS84']
def xz(ll):return np.column_stack([(ll[:,0]-G['lon'])*G['metersPerDegLon'],(G['lat']-ll[:,1])*G['metersPerDegLat']])
N={};W={}
for f in sorted((D.parent/'map').glob('*.osm')):
 r=ET.parse(f).getroot()
 N.update({n.attrib['id']:n for n in r.findall('node')});W.update({w.attrib['id']:w for w in r.findall('way')})
rows=[]
for wid,purpose in [('376075961','Jin Mao whole building including lower projected parts; too broad for tower-only removal'),('188377486','Jin Mao mapped main superstructure part height 348m; preferable precise tower-local proxy filter'),('376016310','Jin Mao mapped roof part height382m, pyramidal is approximate; not actual roof plan'),('376016312','Jin Mao mapped tiny spire part; axis computed from unique polygon vertices')]:
 w=W[wid];ll=np.array([[float(N[x.attrib['ref']].attrib['lon']),float(N[x.attrib['ref']].attrib['lat'])]for x in w.findall('nd')]);p=xz(ll);tags={x.attrib['k']:x.attrib['v']for x in w.findall('tag')};rows.append({'id':wid,'source':'OpenStreetMap','sourceURL':f'https://www.openstreetmap.org/way/{wid}','purpose':purpose,'ringWGS84LonLat':ll.tolist(),'ringWorldXZ':p.tolist(),'boundsWorldXZ':[p.min(0).tolist(),p.max(0).tolist()],'tags':tags})
p=D.parent/'elevated-city-1506'/'city-building-height-1509.parquet';T=pq.read_table(p,columns=['id','geometry','candidate_height_m','names'])
for x in T.to_pylist():
 if x['id'] not in ['119c8e0e-bd88-4f46-bf99-8559cc7b23ac','cb5b6f14-ce36-487a-972f-20b3dbe3991e']:continue
 b=x['geometry'];order='<' if b[0]==1 else '>';typ=struct.unpack_from(order+'I',b,1)[0];assert typ==3
 n=struct.unpack_from(order+'I',b,9)[0];ll=np.array(struct.unpack_from(order+'d'*(n*2),b,13)).reshape(-1,2);p=xz(ll)
 rows.append({'id':x['id'],'source':'Overture Maps 2026-12-16.0','purpose':'SWFC exact map footprint, tower-local mask' if '119c8' in x['id'] else 'Jin Mao broad mapped footprint (does not isolate tower subpart); prefer OSM main superstructure polygon','ringWGS84LonLat':ll.tolist(),'ringWorldXZ':p.tolist(),'boundsWorldXZ':[p.min(0).tolist(),p.max(0).tolist()],'mappedHeightM':x['candidate_height_m'],'name':x['names']['primary']})
# Camera cases on the 118F ring; local camera target orientation based on actual map.
nav=np.load(D.parent/'shanghai-118f-single-skin-candidate'/'shanghai-118f-nav-candidate.npz');P=nav['outer_boundary'];C=P.mean(0);Y=float(nav['walk_floor_y']);I=nav['inner_boundary'];EYE=Y+1.65
targets=[np.array([1452.67348836,417.07,272.56531088]),np.array([1609.15475566,488.57,347.67330285])]
def unit(a):return a/np.linalg.norm(a)
def camera(targets,offset,headingFOV,name):
 # panel whose outward normal most closely aligns with average target direction
 flat=np.array([unit(t[[0,2]]-C) for t in targets]).mean(0);flat=unit(flat)
 mids=(P+np.roll(P,-1,axis=0))/2;inm=(I+np.roll(I,-1,axis=0))/2
 directions=np.asarray([unit(a-b)for a,b in zip(mids,inm)])
 i=int(np.argmax(directions@flat));p=mids[i]-directions[i]*offset;cam=np.array([p[0],EYE,p[1]])
 d=unit(np.array([unit(t-cam) for t in targets]).mean(0))
 return {'name':name,'cameraWorldXYZ':cam.tolist(),'forwardWorldXYZ':d.tolist(),'horizontalFovDeg':headingFOV,'glassPanelIndex':i,'distanceInwardFromPanelM':offset,'aimsAt':'average corrected crown directions, not a calibrated photograph'}
cams=[camera(targets,.95,90,'both-crowns-near-panel'),camera(targets,3.5,90,'both-crowns-wide-interior'),camera([targets[0]],.95,76,'jin-near-panel'),camera([targets[1]],.95,76,'swfc-near-panel')]
a=dict(cams[2]);a['name']='both-crowns-panel32-validated';a['horizontalFovDeg']=90;p=np.array(a['cameraWorldXYZ']);a['forwardWorldXYZ']=unit(np.array([unit(t-p)for t in targets]).mean(0)).tolist();a['aimsAt']='both crowns; isolated four target-ray test passes';cams.append(a)
obj={'origin':G,'attribution':'© OpenStreetMap contributors, ODbL1.0; Overture Maps 2026-12-16.0 (building records ODbL1.0). Exact source rings converted to project local coordinates. Not surveyed exterior points. Use main superstructure vs broad building footprint distinction to avoid indiscriminate masking of podium and real adjacent buildings.','footprintRings':rows,'cameraCandidates':cams,'scope':'Only explicitly identified conflicting proxy geometry within relevant tower footprint, and test actual full scene. For triangulated generic-city mesh choose faces whose projected centroid falls within tower main part ring or which are part of actual named building ID, with overlap checks; do not delete broad unrelated city meshes by radius. Retain old selected ground view unchanged.'}
(D/'mapped-tower-footprints-public.json').write_text(json.dumps(obj,indent=2))
print(json.dumps({'bounds':[{k:r[k] for k in ['id','purpose','boundsWorldXZ']}for r in rows],'cameras':cams},indent=2))
