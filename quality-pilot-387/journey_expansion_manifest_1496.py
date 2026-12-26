"""Evidence-led journey contract: connected future walk/ferry/vertical
visitor simulation, all coordinates in the existing Bund metric frame.
No new mesh or playable state asserted. Route gaps remain blocked until
public access and surveyed geometry qualify. Ferry path is mapped
service line with estimated cruise kinetics; no real purchase or booking.
"""
import json,math,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');G=json.load(open(p/'journey-map-plan-1493-public.json'));A=G['anchors'];paths=G['mappedFootpathCandidates']
refs={
 'ferryTransportOfficial':'https://english.shanghai.gov.cn/en-Individuals-Transportation-PublicTransport/20260813/474fc35ff5a54d51aeeb68b2cb981088.html',
 'citywalkOfficial':'https://english.shanghai.gov.cn/en-FAQs-StudyinShanghai/20251124/9f1658ae899240d19c52784bddfed782.html',
 'ferryBoardingOfficial':'https://jtw.sh.gov.cn/zsk/20210609/d0fd0be6890749e9b4831fc0b750cc30.html',
 'ferryPaymentOfficial':'https://jtw.sh.gov.cn/zsk/20220713/aeb45913313249b68953c35e4f52c06e.html',
 'ferryForeignPayment2026':'https://english.shanghai.gov.cn/en-Latest-WhatsNew/20261120/9bc15216333f460ea070fdc0720c8724.html',
 'ferryVessel2025':'https://www.gzw.sh.gov.cn/shgzw_zxzx_gqdt/20250421/36fe74d810904cfdbb6a7eacd4405954.html',
 'ferryDimensions':'https://www.shipoe.com/news/show-67692.html',
 'jinlingReplacement2026':'https://www.jfdaily.com/staticsg/res/html/web/newsDetail.html?id=1194084',
 'dongchangReplacement2026':'https://www.shobserver.com/sgh/detail?id=4091355',
 'pearlOfficial':'https://www.meet-in-shanghai.net/en/pudong-new-area/the-oriental-pearl-tv-tower-341119/',
 'pearlGlassEngineer':'https://www.archina.com/index.php?a=show&g=portal&id=2645&m=index',
 'pearlGlassGeometry':'https://m.thepaper.cn/newsDetail_forward_2275979',
 'pearlStructure':'https://www.cnssce.org/50/201308/1220.html',
 'pearlLift':'https://english.shanghai.gov.cn/en-Editor%27sPick-StudyinShanghai/20250902/fd45b0ef25eb4ab5aae444338cc83225.html',
 'pearlOfficialGate1':'https://english.shanghai.gov.cn/en-Individuals-Tourism-Servicecenters/20260813/0e823371f2384a3e9552dacda2bb216f.html',
 'pudongRingStructure':'https://www.cnssce.org/32/201301/1596.html',
 'pudongFutureNotPresent':'https://english.shanghai.gov.cn/en-Latest-WhatsNew/20261030/a12d0621f3e84427972bab864e52a543.html',
 'shanghaiTowerVisitorRoute':'https://www.shanghaitower.com/news_1/7.html',
 'shanghaiTowerOfficialSightseeing':'https://en.shanghaitower.com/shagnhai.html',
 'shanghaiTowerElevatorManufacturer':'https://www.mebs.com/resources/projects/008/index.html',
 'shanghaiTowerExhibition2026':'https://whlyj.sh.gov.cn/gqfc/20260213/0c90ec687d7d46bfa419d9bb865aaf09.html',
 'shanghaiTowerOfficialHours2026':'https://english.shanghai.gov.cn/en-ShanghaiMust-Visit/20261211/0bb9ab75754d46f3a9aa697abfbdd8f4.html',
 'shanghaiTowerVisitorLift':'https://www.meet-in-shanghai.net/cn/guide/from-the-ground-to-the-clouds-chinas-tallest-building-vertical-depth-tour-697608/',
 'shanghaiTowerFacadeDesign':'https://www.gensler.com/uploads/document/242/file/Shanghai_Tower_Facade_Design_Process_11_10_2011.pdf'}
# Existing geometric corridor remains distinct from placeholder planned paths.
routes=[]
for q in paths:
 routes.append({k:q[k]for k in ('from','to','status','strict','mappedLengthM','startUnmappedGapM','endUnmappedGapM','uncorroboratedRoadLinkM','mappedStepLengthM','mappedBridgeLengthM','polylineXZ')if k in q}|{'walkableInCurrentBuild':False,'requiredBeforeActivation':['source-conditioned public pedestrian geometry','resolve all endpoint connector gaps','verify stairs/ramps and current gate access','continuous collision/clearance test','day/night translated physical views']})
def ferry_profile(service,nominal_speed=7.6*1852/3600,accel=.15):
 # Arc-length travel along mapped service trace, smooth constant
 # acceleration estimate. Real speed varies and track not measured.
 ways=service['mappedWays'];assert len(ways)==1
 pts=np.asarray(ways[0]['polylineXZ'],float);s=np.array(A[service['from']]['localXZ']);e=np.array(A[service['to']]['localXZ'])
 if np.linalg.norm(pts[0]-s)>np.linalg.norm(pts[-1]-s):pts=pts[::-1]
 seg=np.linalg.norm(np.diff(pts,axis=0),axis=1);L=float(seg.sum());distAccel=nominal_speed**2/(2*accel);assert L>2*distAccel
 ta=nominal_speed/accel;tc=(L-2*distAccel)/nominal_speed;duration=2*ta+tc
 return {'routeRelationId':service['relationId'],'from':service['from'],'to':service['to'],'nominalMappedLengthM':L,'mappedTraceXZ':pts.tolist(),'startMappedGapM':float(np.linalg.norm(pts[0]-s)),'endMappedGapM':float(np.linalg.norm(pts[-1]-e)),'speedCapMPerS':nominal_speed,'inferredAccelerationMPerS2':accel,'illustrativeTimeS':duration,'travelTimeEstimateOnly':True,'modeledBoardingBlockedUntilDocked':True,'movingDeckUsesVesselLocalFrame':True,'geometryStatus':'planning only; exact vessel/pontoon transition requires source','source':'ferryTransportOfficial; ferryVessel2025; ferryDimensions; mapped route ODbL'}
fer=[ferry_profile(q)for q in G['ferryServices']]
fer[0].update({'id':'dongjin','westPublishedOperatingWindowLocal':['07:15','18:30'],'eastPublishedOperatingWindowLocal':['07:15','18:15'],'simulatedFareCNY':2,'vesselCandidate':'Shanghai Ferry 11/12 2025 battery-electric; verify actual vessel/date','vesselKnownDimensionsM':{'length':27.,'beam':10.6},'terminalRevisionWarning':'2026 October/November landing replacement. Older photos are historical reference only.'})
fer[1].update({'id':'dongfu','westPublishedOperatingWindowLocal':['07:00','21:00'],'eastPublishedOperatingWindowLocal':['07:15','21:00'],'simulatedFareCNY':2,'vesselCandidate':'Not yet verified; do not substitute Dongjin vessel as factual.'})
stages=[
 {'id':'bund_walk','type':'walk','status':'existing 495.8m capture approach, realism in progress','next':['west_day_approach','west_evening_approach']},
 {'id':'west_day_approach','type':'walk','status':'mapped candidate blocked pending survey','from':'bund_existing_south','to':'jinling_ferry_stop','next':['dongjin_ticket_queue']},
 {'id':'west_evening_approach','type':'walk','status':'mapped candidate has unverified road links; blocked','from':'bund_existing_south','to':'fuxing_ferry_stop','next':['dongfu_ticket_queue']},
 {'id':'dongjin_ticket_queue','type':'simulated_access','status':'public workflow evidenced, exact hall/gates pending','requires':['service_operating','virtual_ticket','marked_queue'],'next':['dongjin_board']},
 {'id':'dongfu_ticket_queue','type':'simulated_access','status':'public workflow evidenced, exact hall/gates pending','requires':['service_operating','virtual_ticket','marked_queue'],'next':['dongfu_board']},
 {'id':'dongjin_board','type':'walk_moving_connector','status':'blocked until post-replacement gangway and vessel geometry validated','requires':['vessel_docked','arriving_passengers_disembarked','gate_open','gangway_aligned'],'next':['dongjin_cross']},
 {'id':'dongfu_board','type':'walk_moving_connector','status':'blocked until actual pier and vessel geometry validated','requires':['vessel_docked','arriving_passengers_disembarked','gate_open','gangway_aligned'],'next':['dongfu_cross']},
 {'id':'dongjin_cross','type':'moving_platform','status':'mapped ferry service trace, illustrative speed only','requires':['passenger_onboard','boarding_gate_closed'],'next':['dongjin_disembark']},
 {'id':'dongfu_cross','type':'moving_platform','status':'mapped ferry service trace, illustrative speed only','requires':['passenger_onboard','boarding_gate_closed'],'next':['dongfu_disembark']},
 {'id':'dongjin_disembark','type':'walk_moving_connector','status':'blocked pending east gangway survey','requires':['vessel_docked','gangway_aligned','gate_open'],'next':['pudong_waterfront']},
 {'id':'dongfu_disembark','type':'walk_moving_connector','status':'blocked pending east gangway survey','requires':['vessel_docked','gangway_aligned','gate_open'],'next':['pudong_waterfront']},
 {'id':'pudong_waterfront','type':'walk','status':'mapped candidate with 224m unresolved road evidence; route via actual waterfront/Jinmao citywalk, not blind shortest path','next':['pearl_plaza_entry']},
 {'id':'pearl_plaza_entry','type':'simulated_access','status':'gate location and bag/security queue need current survey','requires':['virtual_ticket','security_cleared','public_gate_verified'],'next':['pearl_lift_263']},
 {'id':'pearl_lift_263','type':'vertical_moving_platform','status':'7m/s reported elevator; cab/shaft/doors exact route unverified','targetHeightM':263.,'nominalSpeedMPerS':7.,'requires':['elevator_doors_closed','passenger_in_cab'],'next':['pearl_263_deck']},
 {'id':'pearl_263_deck','type':'walk','status':'enclosed observation deck nominal height verified, floor layout unverified','targetHeightM':263.,'next':['pearl_259_connector','pearl_351_optional','pearl_descent']},
 {'id':'pearl_259_connector','type':'walk_vertical_connector','status':'target 259m verified; actual stairs/transfer layout unverified, no teleport','next':['pearl_259_glass']},
 {'id':'pearl_259_glass','type':'walk','status':'glass annulus geometry pilot based on verified envelope; detailed actual railing/support/connection pending','targetHeightM':259.,'next':['pearl_263_deck','pearl_descent']},
 {'id':'pearl_351_optional','type':'vertical_moving_platform','status':'Space Capsule nominal 351m; ticket and transfer cab route pending','targetHeightM':351.,'next':['pearl_263_deck','pearl_descent']},
 {'id':'pearl_descent','type':'vertical_moving_platform','status':'actual public descent route and optional 90m/78m/0m levels require survey','next':['lujiazui_walk']},
 {'id':'lujiazui_walk','type':'walk','status':'actual existing elevated ring/corridor map; connector gaps and ticket lobby exact entrance unverified','next':['shanghai_tower_entry']},
 {'id':'shanghai_tower_entry','type':'simulated_access','status':'northwest ticket lobby official; entrance/queue geometry unverified','requires':['virtual_ticket','simulated_security','public_entrance_verified'],'next':['shanghai_tower_b1']},
 {'id':'shanghai_tower_b1','type':'walk','status':'2026 renovated exhibit: ~100m wall, 90m flexible screen, tactile shikumen; exact plan and textures pending','next':['shanghai_tower_b2']},
 {'id':'shanghai_tower_b2','type':'walk_vertical_connector','status':'escalator to B2 shuttle elevator, exact geometry pending','next':['shanghai_tower_lift_118']},
 {'id':'shanghai_tower_lift_118','type':'vertical_moving_platform','status':'~55s visitor ascent, reported 18m/s actual visitor speed; cab detail pending','targetHeightM':546.,'nominalAscentS':55.,'requires':['elevator_doors_closed','passenger_in_cab'],'next':['shanghai_tower_118']},
 {'id':'shanghai_tower_118','type':'walk','status':'360° triangular ring deck, >1000m²; exact current layout and transferable materials pending','targetHeightM':546.,'next':['shanghai_tower_optional_upper','shanghai_tower_descent']},
 {'id':'shanghai_tower_optional_upper','type':'vertical_moving_platform','status':'125/126F optional SKY632 damper experience, separate ticket/access geometry unverified','next':['shanghai_tower_118','shanghai_tower_descent']},
 {'id':'shanghai_tower_descent','type':'vertical_moving_platform','status':'B2 exit and souvenir area visitor route, survey pending','next':[]}]
# Verify all links resolve; no traversal skips board/landing or lift.
ids={x['id']for x in stages};assert all(n in ids for x in stages for n in x['next'])
rep={'goal':'One continuous physical Shanghai experience from the Bund via a real passenger ferry to Pudong, Oriental Pearl tower observation levels and Shanghai Tower observation deck, day/night where operationally appropriate. Visual quality first; final delivery platform later.','coordinateFrame':G['originWGS84'],'sources':refs,'routeGeometry':routes,'ferries':fer,'stages':stages,'pearlGeometryFacts':{'overallHeightM':468,'lowerSphereDiameterM':50.,'mainSphereDiameterM':45.,'spaceSphereDiameterM':14.,'glassFloorNominalHeightM':259.,'indoorDeckNominalHeightM':263.,'glassRingReportedCircumferenceM':150.,'glassWalkWidthM':2.15,'radialModules':24,'structuralColumnDiameterM':9.,'diagonalSupportDiameterM':7.},'shanghaiTowerFacts':{'overallHeightM':632.,'mainObservationFloor':118,'nominalDeckHeightM':546.,'deckAreaM2LowerBound':1000.,'roundedTriangularRing':True,'current2026B1Renovated':True,'publicHoursLocal':['08:30','22:00'],'lastEntryLocal':'21:00','optional125_126SeparateAccess':True},'fidelityRules':['No new segment is playable by default without reconstructed continuous collision navigability.','Do not silently invent current boarding steps, gate, deck or elevator positions.','Day/night lighting does not imply unavailable real-world ferry services are operating.','Raw source photo/video use only when authorized and licensed; reference-only sources must never be embedded.','Upcoming Pearl Plaza and skyway construction is not present-day geometry.','High-elevation vista must use actual shared world terrain/building geometry, not flat skyline panorama alone.'],'limits':'Planning contract, no newly delivered playable geometry. Public access and operation times are dated evidence not future guarantee.'}
(p/'journey-contract-1496-public.json').write_text(json.dumps(rep,indent=2));print('journey stages',len(stages),'mapped route candidates',len(routes),'ferry illustrative times seconds',[(x['id'],round(x['illustrativeTimeS'],1),x['startMappedGapM'],x['endMappedGapM'])for x in fer])
