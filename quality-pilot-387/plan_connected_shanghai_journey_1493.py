"""Geographic planning for the expanded Shanghai journey in existing
Bund local coordinates. OSM data is map evidence, not a surveyed
walking/pier/deck mesh. Strict graph prefers marked pedestrian links,
explicitly records disconnected endpoint/gate gaps and unverified roads.
Ferry route is a mapped service trace, not a vessel's actual track.
No indoor route geometry fabricated here.
"""
import json,math,heapq,xml.etree.ElementTree as ET,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'journey-expansion-1493';N={};W={};R={}
for f in sorted((d/'map').glob('*.osm')):
 root=ET.parse(f).getroot()
 for n in root.findall('node'):N[n.attrib['id']]=n
 for w in root.findall('way'):W[w.attrib['id']]=w
 for r in root.findall('relation'):R[r.attrib['id']]=r
lat0,lon0=31.239699856274573,121.48613468143118
def xz(lat,lon):return np.array([(lon-lon0)*95183.2,(lat0-lat)*111324.7])
def ll(v):return [float(lat0-v[1]/111324.7),float(lon0+v[0]/95183.2)]
P={i:xz(float(n.attrib['lat']),float(n.attrib['lon'])) for i,n in N.items()}
def tags(e):return {t.attrib['k']:t.attrib['v']for t in e.findall('tag')}
def nodes(w):return [n.attrib['ref']for n in w.findall('nd')if n.attrib['ref']in P]
def center(w):return np.mean([P[i]for i in nodes(W[w])],axis=0)
E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);anchors={}
def anchor(name,kind,pt,source,limits):
 anchors[name]={'kind':kind,'localXZ':np.asarray(pt).tolist(),'latLon':ll(pt),'source':source,'limits':limits}
anchor('bund_existing_south','existingVerifiedWalk',np.array([E[-1,1],E[-1,0]]),'physical-walk-envelope-500.json','Existing walk endpoint, not yet attached to added routes.')
anchor('bund_existing_north','existingVerifiedWalk',np.array([E[0,1],E[0,0]]),'physical-walk-envelope-500.json','Existing walk endpoint.')
for name,id in [('jinling_ferry_stop','530696825'),('dongchang_ferry_stop','530695728'),('dongchang_night_ferry_stop','8496653324'),('fuxing_ferry_stop','1168464095')]:
 anchor(name,'mappedFerryStop',P[id],f'https://www.openstreetmap.org/node/{id}','Mapped service stop; exact ticket hall, pontoon and gangway geometry requires surveyed evidence.')
anchor('dongchang_pier_building','mappedBuilding',center('10639412'),'https://www.openstreetmap.org/way/10639412','Mapped building centroid, not verified exit.')
anchor('pearl_ring_viewpoint','mappedPedestrianBridge',P['4463371991'],'https://www.openstreetmap.org/node/4463371991','Mingzhu Ring pedestrian bridge landmark, layer/elevation to be verified against source.')
# OSM southern plaza gates, not assigned official numbered gate labels.
for name,id in [('pearl_plaza_gate_west','7113864540'),('pearl_plaza_gate_east','1776086135')]:
 anchor(name,'mappedBarrierGate',P[id],f'https://www.openstreetmap.org/node/{id}','Mapped gate; visitor gate number and actual current route availability unverified.')
anchor('pearl_tower_center','mappedBuilding',center('40778038'),'https://www.openstreetmap.org/way/40778038','Mapped base polygon centroid, not the exact axis; reconcile existing measured tower model.')
anchor('shanghai_tower_center','mappedBuilding',center('165792123'),'https://www.openstreetmap.org/way/165792123','Building footprint centroid; not visitor entrance.')
anchor('shanghai_tower_observatory_poi','mappedPOI',P['4339617605'],'https://www.openstreetmap.org/node/4339617605','Mapped point of interest; do not treat as street entrance or deck geometry.')
anchor('shanghai_tower_mapped_entrance','mappedEntrance',P['8948895828'],'https://www.openstreetmap.org/node/8948895828','Entrance tag only; official ticket lobby is near Yincheng Middle Road × Huayuan Shiqiao Road, entrance identity must be checked.')
# Public graph based on way topology; no phantom links between distinct
# elevated/ground nodes. Explicit road fallback is labelled unverified.
allowed={'footway','path','pedestrian','steps','living_street','corridor','service','residential','unclassified','tertiary','secondary','tertiary_link','secondary_link','cycleway','track','platform'}
good={'footway','path','pedestrian','steps','living_street','corridor','platform'}
A={};allEdges=[];water=[];buildings=[]
for id,w in W.items():
 t=tags(w);ns=nodes(w)
 if len(ns)<2:continue
 if t.get('natural')=='water' or t.get('waterway')=='riverbank':water.append(np.array([P[i]for i in ns]))
 if t.get('building') and len(ns)>=4:buildings.append(np.array([P[i]for i in ns]))
 h=t.get('highway','')
 if h not in allowed or t.get('foot')=='no' or t.get('access')in ('private','no') or t.get('construction'):continue
 if t.get('area')=='yes' and h in ('footway','pedestrian','platform'):
  # boundary topology is weaker evidence than explicit mapped footway.
  isArea=True
 else:isArea=False
 foot=t.get('foot','');sidewalk=t.get('sidewalk','');explicit=h in good or foot in ('yes','designated','permissive') or sidewalk in ('yes','both','left','right','separate')
 if h=='cycleway' and foot not in ('yes','designated','permissive'):continue
 if h in ('secondary','secondary_link') and not explicit:continue
 penalty=1.0 if h in good else (1.4 if explicit else 4.5)
 if h=='steps':penalty*=1.2
 if isArea:penalty*=1.35
 if t.get('access') in ('customers','permissive'):penalty*=1.15
 meta={'wayId':id,'highway':h,'footEvidence':explicit,'areaBoundary':isArea,'layer':t.get('layer','0'),'bridge':t.get('bridge'),'tunnel':t.get('tunnel'),'level':t.get('level'),'name':t.get('name:en')or t.get('name'),'access':t.get('access'),'surface':t.get('surface')}
 for a,b in zip(ns[:-1],ns[1:]):
  if a==b:continue
  l=float(np.linalg.norm(P[a]-P[b]))
  if l<.05:continue
  A.setdefault(a,[]).append((b,l*penalty,l,meta));A.setdefault(b,[]).append((a,l*penalty,l,meta));allEdges.append((a,b,meta))
keys=list(A);xy=np.array([P[k]for k in keys]);assert keys
def nearest(point,limit=60,count=8):
 dis=np.linalg.norm(xy-point,axis=1);ix=np.argsort(dis)[:count];return[(keys[i],float(dis[i]))for i in ix if dis[i]<=limit]
def dijkstra(start,end,strict=True):
 st=np.array(anchors[start]['localXZ']);en=np.array(anchors[end]['localXZ']);ss=nearest(st);ee=nearest(en)
 if not ss or not ee:return {'from':start,'to':end,'status':'disconnected mapped endpoint','startNearestGraphM':float(np.min(np.linalg.norm(xy-st,axis=1))),'endNearestGraphM':float(np.min(np.linalg.norm(xy-en,axis=1)))}
 # Multi-source endpoint candidate gap cost; gap never treated as
 # verified walk. Keep all reported unconnected links.
 D={n:d*4 for n,d in ss};Q=[(v,k)for k,v in D.items()];heapq.heapify(Q);prev={};endcost={n:d*4 for n,d in ee};best=None
 while Q:
  v,k=heapq.heappop(Q)
  if v>D.get(k,np.inf)+1e-7:continue
  if best and v>=best[0]:break
  if k in endcost:
   c=v+endcost[k]
   if best is None or c<best[0]:best=(c,k)
  for n,c,l,m in A[k]:
   if strict and not m['footEvidence']:continue
   # Prefer explicit pedestrian graph, retain unknown road edges only
   # in fallback candidate, not claim as safe legal actual access.
   nv=v+c
   if nv<D.get(n,np.inf):D[n]=nv;prev[n]=(k,l,m);heapq.heappush(Q,(nv,n))
 if best is None:return {'from':start,'to':end,'status':'no connected mapped route','strict':strict}
 k=best[1];ns=[k];es=[]
 while k in prev:
  old,l,m=prev[k];es.append({'fromNode':old,'toNode':k,'lengthM':l,**m});ns.append(old);k=old
 ns=ns[::-1];es=es[::-1];sg=float(np.linalg.norm(P[ns[0]]-st));eg=float(np.linalg.norm(P[ns[-1]]-en));unc=sum(q['lengthM']for q in es if not q['footEvidence']);steps=sum(q['lengthM']for q in es if q['highway']=='steps');bridges=sum(q['lengthM']for q in es if q['bridge']and q['bridge']!='no');return {'from':start,'to':end,'status':'mapped candidate only, survey required','strict':strict,'mappedLengthM':sum(q['lengthM'] for q in es),'startUnmappedGapM':sg,'endUnmappedGapM':eg,'uncorroboratedRoadLinkM':unc,'mappedStepLengthM':steps,'mappedBridgeLengthM':bridges,'polylineXZ':[P[n].tolist()for n in ns],'edgeCount':len(es),'edges':es}
# Route via actual government Citywalk East bank itinerary. Tower gate
# candidates both tested separately, not chosen as confirmed gate.
pairs=[('bund_existing_south','jinling_ferry_stop'),('bund_existing_south','fuxing_ferry_stop'),('dongchang_ferry_stop','pearl_ring_viewpoint'),('pearl_ring_viewpoint','pearl_plaza_gate_west'),('pearl_ring_viewpoint','pearl_plaza_gate_east'),('pearl_plaza_gate_west','shanghai_tower_mapped_entrance'),('dongchang_night_ferry_stop','pearl_ring_viewpoint')]
paths=[]
for a,b in pairs:
 q=dijkstra(a,b,True)
 if q.get('status')!='mapped candidate only, survey required':q=dijkstra(a,b,False)
 paths.append(q);print(a,b,{k:q[k]for k in q if k not in ('edges','polylineXZ','from','to')},flush=True)
ferries=[]
for rid,st,en in [('18785740','jinling_ferry_stop','dongchang_ferry_stop'),('18785739','fuxing_ferry_stop','dongchang_night_ferry_stop')]:
 r=R[rid];t=tags(r);ways=[]
 for a in r.findall('member'):
  if a.attrib['type']=='way' and a.attrib['ref'] in W:
   ns=nodes(W[a.attrib['ref']]);pts=np.array([P[i]for i in ns]);ways.append({'wayId':a.attrib['ref'],'polylineXZ':pts.tolist(),'mappedLengthM':float(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum())})
 ferries.append({'relationId':rid,'source':f'https://www.openstreetmap.org/relation/{rid}','name':t.get('name'),'openingHoursMap':t.get('opening_hours'),'from':st,'to':en,'mappedWays':ways,'straightLineStopDistanceM':float(np.linalg.norm(np.array(anchors[st]['localXZ'])-np.array(anchors[en]['localXZ']))),'limits':'Mapped service way, not measured GPS vessel track; approach maneuvers, pontoons and actual sailing path need source, operational timetable verify separately.'})
rep={'originWGS84':{'lat':lat0,'lon':lon0,'metersPerDegLon':95183.2,'metersPerDegLat':111324.7},'osmAttribution':'© OpenStreetMap contributors, ODbL 1.0; API v0.6 map Dec26 2026','osmNodeCount':len(N),'osmWayCount':len(W),'osmRelationCount':len(R),'pedestrianGraphNodes':len(A),'pedestrianGraphEdges':len(allEdges),'anchors':anchors,'mappedFootpathCandidates':paths,'ferryServices':ferries,'limits':'Mapped candidate route only; gaps explicit; no new walkable or photorealistic geometry, no verified accessibility/entrance or current operations from map alone. Use source licensing and current official facts for simulation.'}
(d/'journey-map-plan-1493-public.json').write_text(json.dumps(rep,indent=2))
# Graph diagnostic shown in existing metric frame, north up.
ww,hh=1500,1800;points=[np.array(x['localXZ']) for x in anchors.values()]+[np.array(x)for q in paths for x in q.get('polylineXZ',[])]+[np.array(x)for f in ferries for w in f['mappedWays']for x in w['polylineXZ']];pts=np.array(points);lo=pts.min(0)-140;hi=pts.max(0)+170;X0,Z0=lo;sc=min((ww-60)/(hi[0]-lo[0]),(hh-90)/(hi[1]-lo[1]));im=Image.new('RGB',(ww,hh),'#202a31');g=ImageDraw.Draw(im);pos=lambda a:((a[0]-X0)*sc,(a[1]-Z0)*sc)
for b in buildings:g.polygon([pos(x)for x in b],fill='#354047')
for a,b,m in allEdges:g.line([pos(P[a]),pos(P[b])],fill='#59666b' if m['footEvidence']else '#3a444a',width=1)
g.line([pos((x,z))for z,x,_,_ in E],fill='#f5f9ee',width=5)
cl=['#ffd36c','#ffb26f','#64e3bf','#9bdf83','#83b0ff','#f18eeb','#8fc9ee']
for q,c in zip(paths,cl):
 if q.get('polylineXZ'):
  for e in q['edges']:
   g.line([pos(P[e['fromNode']]),pos(P[e['toNode']])],fill=c if e['footEvidence']else '#b37054',width=4 if e['footEvidence']else 2)
  for endpoint,node in [('from',q['polylineXZ'][0]),('to',q['polylineXZ'][-1])]:
   a=np.array(anchors[q[endpoint]]['localXZ']);b=np.array(node)
   if np.linalg.norm(a-b)>1:
    for u in np.linspace(0,1,8)[:-1:2]:
     g.line([pos(a+(b-a)*u),pos(a+(b-a)*min(1,u+.08))],fill='#ff726f',width=3)
for f in ferries:
 for w in f['mappedWays']:
  P0=np.asarray(w['polylineXZ']);g.line([pos(x)for x in P0],fill='#51b8fb',width=4)
labels={'bund_existing_south':'Existing Bund south','bund_existing_north':'Existing Bund north','jinling_ferry_stop':'Jinling ferry','dongchang_ferry_stop':'Dongchang ferry','fuxing_ferry_stop':'Fuxing ferry (until 21:00)','pearl_ring_viewpoint':'Mingzhu ring footbridge','pearl_plaza_gate_west':'Pearl plaza gate?','pearl_tower_center':'Oriental Pearl','shanghai_tower_center':'Shanghai Tower','shanghai_tower_mapped_entrance':'Mapped entrance?'}
for k,title in labels.items():
 x,y=pos(anchors[k]['localXZ']);g.ellipse((x-5,y-5,x+5,y+5),fill='#fff');g.text((x+8,y-6),title,fill='white')
g.rectangle((8,8,760,75),fill='#141d24');g.text((16,15),'SHANGHAI JOURNEY - geographic planning only, not a playable scene',fill='white');g.text((16,35),'White = current walk; colors = mapped candidate footpaths; blue = ferry trace',fill='white');g.text((16,53),'Source: OpenStreetMap contributors, ODbL; rust = weak road links, dotted red = unmapped connectors.',fill='white')
im.save(d/'journey-map-1493-public.png');print('map graph',len(A),len(allEdges),'ferries',[(q['name'],q['straightLineStopDistanceM'])for q in ferries],flush=True)
