"""Source-linked supplement to journey-contract-1496. Route semantics only.
Do not use OSM POIs or historic tourist descriptions as proof of exact doors.
No existing world/route edited; exact new public access must still be surveyed.
"""
from pathlib import Path
import json,math,xml.etree.ElementTree as ET
D=Path(__file__).resolve().parent;J=D.parent
prior=json.loads((J/'journey-contract-1496-public.json').read_text())
C=prior['coordinateFrame'];lat0=C['lat'];lon0=C['lon']
root=ET.parse(J/'map/journey-corridor.osm').getroot()
nodes={n.get('id'):n for n in root.findall('node')}
def xyz(id):
 n=nodes[id];lat=float(n.get('lat'));lon=float(n.get('lon'));return [(lon-lon0)*C['metersPerDegLon'],(lat0-lat)*C['metersPerDegLat']]
def nd(id):
 n=nodes[id];return {'node':id,'lat':float(n.get('lat')),'lon':float(n.get('lon')),'xzM':xyz(id),'osmdatestamp':n.get('timestamp'),'tags':{t.get('k'):t.get('v')for t in n.findall('tag')}}
A=nd('8948895828');B=nd('4339617605')
assert A['tags']['entrance']=='yes' and B['tags']['description']=='Entrance at level B1'
foot=[w for w in root.findall('way')if w.get('id')=='165792123'][0]
ref=[n.get('ref')for n in foot.findall('nd')];ref=ref[:-1]if ref[0]==ref[-1]else ref
X=[xyz(i)for i in ref];center=[sum(p[k]for p in X)/len(X)for k in [0,1]]
assert A['xzM'][0]<center[0] and A['xzM'][1]<center[1]
priorRoute=next(r for r in prior['routeGeometry']if r['to']=='shanghai_tower_mapped_entrance')
end=priorRoute['polylineXZ'][-1]
gap=math.dist(end,A['xzM'])
roadNodes=[nd(i)for i in ['495771117','63305187','495771300','495771302']]
# Retain only relevant source facts; no redistribution of site photographs.
S={
 'towerOpening':'https://www.shanghaitower.com/news_1/7.html',
 'towerOpeningEnglish':'https://en.shanghaitower.com/news_1/7.html',
 'towerOfficialRoute':'https://en.shanghaitower.com/shagnhai.html',
 'towerEntranceMap':'https://en.shanghaitower.com/building.html',
 'towerAccessFromMetro':'https://en.shanghaitower.com/Publictransit.html',
 'tower2026B1Official':'https://whlyj.sh.gov.cn/gqfc/20260213/0c90ec687d7d46bfa419d9bb865aaf09.html',
 'towerActualSupplier':'https://www.mebs.com/resources/projects/008/index.html',
 'towerActualFastest':'https://www.mitsubishielectric.com/en/pr/pdf/2016/0510.pdf',
 'towerOriginalDesign':'https://global.ctbuh.org/resources/papers/download/942-mitsubishi-elevator-equipment-in-shanghai-tower.pdf',
 'pearlGate1':'https://english.shanghai.gov.cn/en-Individuals-Tourism-Servicecenters/20260813/0e823371f2384a3e9552dacda2bb216f.html',
 'pearlTicketProvider':'https://www.kkday.com/en/product/10274-china-shanghai-oriental-pearl-tv-tower-ticket?cid=11798&pkg_oid=546909',
 'pearlManufacturer':'https://www.otis.com/en-KW/our-company/global-projects/project-showcase/oriental-pearl-tower',
 'pearlWittur':'https://www.wittur.com/en/news/news/oriental-pearl-tower-travelling-in-a-modernized-icon.aspx',
 'pearlHistoricDirect':'https://travel.sina.com.cn/china/2008-08-05/175212432.shtml',
 'pearlOperatorLevels':'https://www.opg.cn/en/newsCenter/newsInfo/1765677822486548480.html',
 'pearlReportedCrescentStair':'https://tag.chinawriter.com.cn/member/HFXJ/viewarchives_693661.html',
 'pearlGlass2025':'https://www.thepaper.cn/newsDetail_forward_31047451',
}
stages=[
 {'id':'pearl_public_gates','type':'walk/simulated access','next':['pearl_ticket_checkpoint'],'evidence':['pearlGate1','pearlTicketProvider'],'confirmed':'Gate No 1 has current municipal service center; ticket listing specifies Plaza Gates 1,2 or8.','unknown':'Exact outdoor route from ring to any validated gate and queue geometry.'},
 {'id':'pearl_ticket_checkpoint','type':'walk/simulated access','next':['pearl_0_to_90_car','pearl_direct_263_candidate'],'evidence':['pearlTicketProvider','pearlHistoricDirect'],'confirmed':'Ticket provider specifies stairs from Plaza to checkpoint by right side of welcome sign.','unknown':'Whether queue leads to 90m branch and/or separate 263 high-speed public elevator bank today. Do not implement both as authentic simultaneous routes without evidence.'},
 {'id':'pearl_0_to_90_car','type':'vertical-platform','next':['pearl_90_transfer'],'evidence':['pearlManufacturer','pearlWittur'],'confirmed':'Round, fully glazed panoramic cab ground to Space City; 2.5m/s; separate curved doors.','nominalHeightM':[0,90],'travelMinS':36,'unknown':'Actual embarkation floor, exact arrival/door orientations/visitor current operation. No forced 90m stop.'},
 {'id':'pearl_90_transfer','type':'walk','next':['pearl_90_outdoor','pearl_90_to_263_candidate','pearl_90_to_0_return'],'evidence':['pearlManufacturer','pearlWittur','pearlOperatorLevels'],'confirmed':'90m hall and open-air viewing level exist, manufacturer describes transfer.','unknown':'Routing and door layout to either outdoor deck or separate higher-floor bank, ticket package rules.'},
 {'id':'pearl_90_outdoor','type':'walk','next':['pearl_90_transfer'],'nominalHeightM':90,'evidence':['pearlManufacturer','pearlOperatorLevels'],'unknown':'Outdoor loop exact access, fence and stair layout.'},
 {'id':'pearl_90_to_263_candidate','type':'vertical-platform candidate only','next':['pearl_263'],'evidence':['pearlWittur'],'unknown':'Current 90→263 onward passenger cab/stops not independently confirmed; no model or route activation.'},
 {'id':'pearl_direct_263_candidate','type':'vertical-platform candidate only','next':['pearl_263'],'evidence':['pearlHistoricDirect'],'historical':'2008 source separate 7m/s elevator from +4.2m ticket hall to 263m.','unknown':'Current direct elevator routing; no 2026 surveyed entrance.'},
 {'id':'pearl_263','type':'walk','nominalHeightM':263,'next':['pearl_259_connector'],'evidence':['pearlOperatorLevels'],'unknown':'Exact central lift doorway/floor plan.'},
 {'id':'pearl_259_connector','type':'walk-vertical connector','nominalHeightM':[263,259],'next':['pearl_259_glass'],'evidence':['pearlReportedCrescentStair'],'secondaryClaim':'2024 visitor describes curved stair down the 4m height difference.','unknown':'Exact stair run/azimuth, accessibility lift alternative, geometry not confirmed.'},
 {'id':'pearl_259_glass','type':'walk','nominalHeightM':259,'next':['pearl_descent_unverified'],'evidence':['pearlOperatorLevels','pearlGlass2025'],'confirmed':'Public exterior transparent corridor and triple tempered glass layers.','unknown':'Actual exit toward 90 or direct return.'},
 {'id':'pearl_descent_unverified','type':'vertical-platform candidate','next':['pearl_90_transfer','pearl_0_exit'],'unknown':'Exit path depends on ticket/staff and exact public floor routing.'},
 {'id':'pearl_90_to_0_return','type':'vertical-platform','next':['pearl_0_exit'],'evidence':['pearlManufacturer','pearlWittur'],'unknown':'Descent assignment for standard tourist ticket; same nominal route envelope.'},
 {'id':'pearl_0_exit','type':'walk','next':['lujiazui_tower_walk'],'unknown':'Exact public exit doorway to city route.'},
 {'id':'lujiazui_tower_walk','type':'walk','next':['shanghai_nw_ticket_entry'],'unknown':'Preserve prior mapped 1063.4m candidate with 57.29m unresolved gap; no fictitious connection.'},
 {'id':'shanghai_nw_ticket_entry','type':'walk/simulated access','next':['shanghai_b1_exhibit'],'evidence':['towerOpening','towerOpeningEnglish','towerOfficialRoute'],'confirmed':'Ground northwest ticket lobby near Yincheng Middle Road and Huayuanshiqiao Road intersection, ground main tourism entrance to B1.','unknown':'OSM entrance yes points to adjacent mall outline; no proof that this particular threshold is tourist ticket entrance. Current door, stairs or escalator run and ticket/security layout not surveyed.'},
 {'id':'shanghai_b1_exhibit','type':'walk','next':['shanghai_b1_b2_escalator'],'evidence':['tower2026B1Official','towerOpening'],'confirmed':'New exhibit opened Feb13 2026; river-history exhibit with tactile shikumen, white Jiangnan walls/dark tile, five ornamental glass windows, 100m story wall along exhibit, overhead 90m flexible display, model show, dome artwork.','unknown':'Actual shapes, bearings, dimensions, visitor queuing and active exhibit artwork. Model neutral surrogates or original non-copied artwork; do not copy copyrighted exhibits.'},
 {'id':'shanghai_b1_b2_escalator','type':'escalator','next':['shanghai_b2_shuttle_hall'],'evidence':['towerOpening','towerOpeningEnglish'],'confirmed':'Visitors descend B1→B2 by escalator after exhibition.','unknown':'Exact flight elevation, run, width, wall and railing geometry.'},
 {'id':'shanghai_b2_shuttle_hall','type':'walk/simulated queue','next':['shanghai_shuttle_up'],'evidence':['towerActualSupplier','towerOriginalDesign'],'confirmed':'B2 observation shuttle elevator hall; three observation shuttle elevators in documented design.','unknown':'Exact current security/queue route and car assignment, not all lifts attain fastest quoted speed.'},
 {'id':'shanghai_shuttle_up','type':'vertical-platform','next':['shanghai_118'],'evidence':['towerOpeningEnglish','towerActualSupplier','towerActualFastest','towerOriginalDesign'],'confirmed':'~55s public ride in opening article; design 18m/s 3-shuttle bank; one upgraded 20.5m/s B2→119F in ~53s. Closed cabin with animated ceiling display documented by manufacturer.','unknown':'Actual current operating speeds per car, B2 datum and exact 118/119 boarding assignment; no unverified transparent cab. Assume destination 118 for standard visitor; optional 119 separate current access if corroborated.'},
 {'id':'shanghai_118','type':'walk','nominalHeightM':546,'next':['shanghai_shuttle_down','shanghai_optional_upper'],'evidence':['towerOpeningEnglish','towerOfficialRoute'],'confirmed':'Rounded triangular 118F area >1000m², glass curtain, panorama.','unknown':'Exact floor outline/seams, current fixtures, exit gates. 2017 English launch text contains a contradictory 543m travel sentence; explicit 546m floor description and current official route chosen as nominal only.'},
 {'id':'shanghai_optional_upper','type':'vertical-platform optional','next':['shanghai_118','shanghai_shuttle_down'],'evidence':['towerOfficialRoute'],'confirmed':'125/126 SKY632 separate public experience.','unknown':'Extra booking/franchise access and actual interdeck elevator geometry not established.'},
 {'id':'shanghai_shuttle_down','type':'vertical-platform','next':['shanghai_b2_exit_shop'],'evidence':['towerOpeningEnglish','towerActualSupplier'],'unknown':'Actual descent route and exact hall geometry.'},
 {'id':'shanghai_b2_exit_shop','type':'walk','next':[],'evidence':['towerOpeningEnglish'],'confirmed':'B2 gift shop at visit end documented.','unknown':'Actual shop layout, exit stairs/esc to street.'
 }
]
ids={q['id']for q in stages};assert len(ids)==len(stages) and all(n in ids for q in stages for n in q['next'])
assert all(k in S for q in stages for k in q.get('evidence',[]))
# Graph reachability checks alone do not certify public connections.
seen=set();todo=['pearl_public_gates']
while todo:
 k=todo.pop()
 if k in seen:continue
 seen.add(k);todo.extend(next(q for q in stages if q['id']==k)['next'])
assert seen==ids
rep={'status':'supplemental, source-verified state semantics with candidate-only unresolved geometry; NOT playable access', 'sourceLinks':S,'mapEvidence':{'license':'OpenStreetMap ODbL; credit OpenStreetMap contributors','source':'local existing journey-corridor.osm','historicalMappedDoorA':A,'mappedB1POI':B,'buildingWay':foot.get('id'),'vertexAverageXZ':center,'AisNorthwestOfVertexAverage':True,'roadIntersectionMappedNodes':[{'node':r['node'],'xzM':r['xzM']}for r in roadNodes],'minEntranceAToIntersectionM':min(math.dist(A['xzM'],r['xzM'])for r in roadNodes),'distanceMappedA_to_B1POIM':math.dist(A['xzM'],B['xzM']),'priorRouteEndpointXZ':end,'unmappedDistanceEndpointToA_M':gap,'note':'A is unlabeled entrance=yes on mall building way 967281057, geographically NW of main tower polygon. No direct path or current visitor entrance identity inferred.'},'stages':stages,'graphAudit':{'states':len(stages),'edges':sum(len(q['next'])for q in stages),'reachableFromPearlPlaza':len(seen)},'releaseGates':['verify outdoor entrance corridor/endpoints, official/current public visitor routes for transfer branches','actual physical ray checks, swept capsule and moving-car floor/door transitions','validate dimensioned current layouts and actual appearances with independent sources','no teleport across unsurveyed connection; no forced 90m Pearl transfer; no copied proprietary display content']}
(D/'tower-route-transfer-contract-public.json').write_text(json.dumps(rep,indent=2))
print(rep['graphAudit'],gap,rep['mapEvidence']['distanceMappedA_to_B1POIM'])
