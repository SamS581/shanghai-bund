"""Register northern long-range training cameras against known independent
Raffles City East Tower OSM footprint and official 263m height. Correct
small yaw/pitch drift before fitting the separate Lot91 construction mass.
Whole-photo reserve cameras use only known east roof geometry controls;
Lot91 and west tower observations remain excluded from shape fitting.
"""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'views-private.json'));HOLD=json.load(open(p/'holdout-views-private.json'));r=json.load(open(p/'raffles-1246-private.json'));east=np.array(r['east']);west=np.array(r['west']);eObs=np.array(r['sourceObserved'])[:,1,:];hE=np.array([[685,741,370],[682,745,366],[696,753,356]],float);hW=np.array([[620,682,359],[617,678,359],[627,684,349]],float);topE=float(r['topY']);EP=np.stack([east[:,0],np.full(len(east),topE),east[:,1]],1)
def proj(P,q):
 a=(P-np.array(q['C']))@np.array(q['R']).T;h,w=q['shape'];return a[:,:2]/a[:,2,None]*q['F']+[w/2,h/2]
def bbox(P,q):
 a=proj(P,q);return np.array([a[:,0].min(),a[:,0].max(),np.median(a[:,1])])
def register(q,o):
 R=np.array(q['R']);target=np.array([o[:2].mean(),o[2]])
 def q1(a):return {**q,'R':(Rotation.from_euler('yx',a).as_matrix()@R).tolist()}
 def f(a):
  b=bbox(EP,q1(a));return np.r_[np.array([b[:2].mean(),b[2]])-target,a*12]
 sol=least_squares(f,[0,0],bounds=([-.04,-.04],[.04,.04]),loss='soft_l1',f_scale=2,max_nfev=500);qq=q1(sol.x);prior=bbox(EP,q);now=bbox(EP,qq);return qq,{'case':q['name'],'yawPitchDeg':np.degrees(sol.x).tolist(),'priorRoofCenterPx':float(np.linalg.norm([prior[:2].mean()-target[0],prior[2]-target[1]])),'registeredRoofCenterPx':float(np.linalg.norm([now[:2].mean()-target[0],now[2]-target[1]]))}
train=[];cal=[];hold=[];hcal=[]
for q,o in zip(Q,eObs):
 a,b=register(q,o);train.append(a);cal.append(b)
for q,o in zip(HOLD,hE):
 a,b=register(q,o);hold.append(a);hcal.append(b)
# Lot91 separate source observations, unchanged from frozen 1228 manual read.
lot=json.load(open(p/'profile-1231-private.json'));O=np.asarray(lot['obs']);old=np.asarray(lot['params']);theta=np.linspace(0,2*np.pi,64,endpoint=False)
# Actual construction site, mapped OSM way; preserve 3m footprint margin.
import xml.etree.ElementTree as ET
z=ET.parse('recovery/queue-678/north-91-1220.osm').getroot();N={q.attrib['id']:(float(q.attrib['lon']),float(q.attrib['lat'])) for q in z.findall('node')};way=next(w for w in z.findall('way') if w.attrib['id']=='442978942');site=np.array([[(N[t.attrib['ref']][0]-121.48613468)*95183.2,(31.23969986-N[t.attrib['ref']][1])*111324.7] for t in way.findall('nd')],'f4')
def ring(a,l):return np.stack([a[0]+a[6+l]*np.cos(theta+a[2]),np.full(len(theta),a[3+l]),a[1]+a[6+l]*np.sin(theta+a[2])],1)
def pred(a,views):return np.array([[bbox(ring(a,l),q) for l in range(3)] for q in views])
def clr(a):return cv2.pointPolygonTest(site,tuple(map(float,a[:2])),True)-max(a[6:9])
# Fit all seven training views, not target holds. Site and street center weak
# independent physical priors; height order enforced.
def f(a):return np.r_[(pred(a,train)-O).ravel(),(a[0]-1145)/15,(a[1]+1702)/15,max(0,3-clr(a))*8,max(0,a[4]-a[3]+5)*3,max(0,a[5]-a[4]+5)*3]
s=least_squares(f,old,bounds=([1070,-1740,-2,180,90,50,10,15,15],[1225,-1600,2,320,210,160,65,70,70]),loss='soft_l1',f_scale=3,max_nfev=1000);a=s.x
hObs=np.array([[[360,418,350],[350,425,444],[350,430,480]],[[361,420,350],[353,429,440],[352,430,473]],[[378,429,347],[375,435,429],[375,436,467]]],float)
eOld=np.abs(pred(old,HOLD)-hObs);eNewRaw=np.abs(pred(a,HOLD)-hObs);eNew=np.abs(pred(a,hold)-hObs);tr=np.abs(pred(a,train)-O)
# West roof was fit separately with only training source observations.
WP=np.stack([west[:,0],np.full(len(west),topE),west[:,1]],1);wr=np.array([bbox(WP,q) for q in HOLD]);wc=np.array([bbox(WP,q) for q in hold])
rep={'knownControl':'OSM mapped east Raffles City office tower footprint 730914401 and CapitaLand published 263m; separate roof geometry only, no target image texture used.','trainingRegistration':cal,'reserveCameraRegistration':hcal,'lot91':{'centerXZ':a[:2].tolist(),'profileHeightsY':a[3:6].tolist(),'profileRadiiM':a[6:9].tolist(),'siteClearanceM':float(clr(a)),'trainMedianPx':float(np.median(tr)),'oldUnregisteredReserveMedianPx':float(np.median(eOld)),'newRawCameraReserveMedianPx':float(np.median(eNewRaw)),'newKnownRoofRegisteredReserveMedianPx':float(np.median(eNew)),'perReserveRegistered':[float(np.median(q)) for q in eNew]},'rafflesWest':{'rawReserveMedianPx':float(np.median(abs(wr-hW))),'knownEastRegisteredReserveMedianPx':float(np.median(abs(wc-hW))),'perReserveRegistered':[float(np.median(q)) for q in abs(wc-hW)]},'limits':'Reserve camera orientation registered solely against separate published East Tower roof, not Lot91 or West Tower observations. Targets needed for evaluation stayed excluded from shape fitting. Roof manual readings approximate, camera drift may partly include footprint error. No rendered validation yet.'}
(p/'registration-1247-public.json').write_text(json.dumps(rep,indent=2));(p/'registration-1247-private.json').write_text(json.dumps({'trainingViews':train,'reserveViews':hold,'lot91Params':a.tolist(),'lot91TrainingObserved':O.tolist(),'lot91ReserveObserved':hObs.tolist(),'rafflesWestReserveObserved':hW.tolist()},indent=2));print(rep,flush=True)
