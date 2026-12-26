"""Independent angular cross-check: fit only distant Yangpu bridge landmarks in an
actual licensed 2017 118F photo. Reserve near SWFC ridge for comparison. Camera
location remains an uncertain deck candidate; bridge center/map and deck level
are approximate visual constraints, not surveyed calibration. No texture use."""
import json,numpy as np,math
from pathlib import Path
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent
B=json.load(open(D.parent/'shanghai-118f-single-skin-candidate'/'distant-river-bridges-public.json'))['bridgeCandidates']['yangpu']
C=np.array(B['centerXZ']);U=np.array(B['axisXZ']);U/=np.linalg.norm(U)
# 2017 Sebastiandoe5 CC BY-SA4.0 image 1920x1080 (verified).
# Manual approximate observations of two red towers at distal bridge, from 3x crop.
# The visible red tower tops and roadway crossing points; source haze means ±2–4px.
# Axis plus direction to right in image, minus to left.
OB=np.array([[1069.7,271.3],[1295.7,267.0],[1070.0,330.0],[1295.3,329.7]])
A=C-301*U;Z=C+301*U
P=np.array([[A[0],204.57,A[1]],[Z[0],204.57,Z[1]],[A[0],49.0,A[1]],[Z[0],49.0,Z[1]]])
# Reserve approximate front crest endpoints SWFC photo (NOT USED TO FIT).
# Source far upper-left roof cap and near lower-right cap visible in actual photo.
# Measured by inspection of 3x crop of original 1920px image; near front corner, not back parapet.
TEST=np.array([[1042.,561.],[1269.,762.]])
W,H=1920,1080
def R(yaw,pitch,roll):
 f=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),-np.cos(yaw)*np.cos(pitch)])
 r=np.array([np.cos(yaw),0,np.sin(yaw)]);u=np.cross(r,f); rr=r*np.cos(roll)+u*np.sin(roll);uu=-r*np.sin(roll)+u*np.cos(roll);return np.stack([rr,uu,f],1)
def project(p,cam,b):
 D=(np.asarray(p)-cam)@R(*b[:3]);f=np.exp(b[3]);return np.column_stack([W/2+f*D[:,0]/D[:,2], H/2-f*D[:,1]/D[:,2]])
def fit(cam,p=P,obs=OB):
 def residual(b):return (project(p,cam,b)-obs).ravel()
 ans=least_squares(residual,[math.radians(55),math.radians(-10),0,np.log(1700)],bounds=([-math.pi,-np.pi/3,-.3,np.log(600)],[np.pi,.7,.3,np.log(5000)]))
 return ans.x,float(np.sqrt(np.mean(residual(ans.x)**2)))
# Deck station possibilities in NE sector; ray check indicates close window plausible.
F=np.load(D.parent/'shanghai-118f-single-skin-candidate'/'shanghai-118f-nav-candidate.npz');outer=F['outer_boundary'];inner=F['inner_boundary'];c=outer.mean(0);candidates=[]
for i in range(len(outer)):
 m=(outer[i]+outer[(i+1)%len(outer)])/2;inn=(inner[i]+inner[(i+1)%len(inner)])/2;v=m-inn;v/=np.linalg.norm(v)
 az=(np.degrees(np.arctan2(m[0]-c[0],-(m[1]-c[1])))%360)
 if not 15<=az<=90:continue
 for dh in [0,6]: # 118 vs possibly 119 photograph; source does not state level.
  pp=m-v*.95;candidates.append(np.array([pp[0],544.22+dh,pp[1]]))
# Test crest front endpoint matching. Photo 118F SW of target, surface v-negative.
rep=json.load(open(D/'twin-upper-roofs-public.json'))['variants']
results=[]
for cam in candidates:
 b,err=fit(cam)
 q={'cameraWorldXYZ':cam.tolist(),'bridgeFitRMSEPx':err,'horizontalFovDeg':float(np.degrees(2*np.arctan(W/2/np.exp(b[3])))),'yawPitchRollDeg':np.degrees(b[:3]).tolist()}
 for name in ['geographic','old-aligned']:
  rr=rep[name]['swfc'];cc=np.array(rr['centerXZ']);th=np.radians(rr['axisAngleXZDeg']);u=np.array([np.cos(th),np.sin(th)]);v=np.array([-np.sin(th),np.cos(th)])
  pts=np.array([cc+u*29.75-v*2.9,cc-u*29.75-v*2.9]);pts=np.column_stack([pts[:,0],np.full(2,rr['topWorldY']),pts[:,1]])
  pix=project(pts,cam,b)
  # assign left/right based on actual projection (photo picks sorted left/right).
  pix=pix[np.argsort(pix[:,0])]
  err2=np.linalg.norm(pix-TEST,axis=1)
  q[name]={'projectedCrestEndpoints':pix.tolist(),'reservedCrestEndpointRMSEPx':float(np.sqrt(np.mean(err2**2))),'reservedEndpointErrorsPx':err2.tolist()}
 results.append(q)
summary={}
for n in ['old-aligned','geographic']:
 a=np.array([x[n]['reservedCrestEndpointRMSEPx']for x in results]);pix=np.asarray([x[n]['projectedCrestEndpoints'] for x in results]);de=pix-TEST;summary[n]={'min':float(a.min()),'median':float(np.median(a)),'max':float(a.max()),'reservedEndpointVerticalAbsMedianPx':float(np.median(abs(de[:,:,1]))),'reservedCrestMidpointVerticalAbsMedianPx':float(np.median(abs(de.mean(1)[:,1])))}
# Camera unknown; compare over all plausible stations, no best station promotion.
report={'source':'https://commons.wikimedia.org/wiki/File:Shanghai_World_Financial_Center_from_Shanghai_Tower.png','sourceCredit':'Sebastiandoe5, CC BY-SA 4.0, 2017-04-24, verified original SHA1 in roof-license-public.json',
'bridgeAnchorSource':'Yangpu map candidate, Tongji documented 602m span and 208m pylon height; deck level approx, bridge center from OSM footprint',
'bridgePointsWorldXYZ':P.tolist(),'bridgeManualPixelPicks':OB.tolist(),'reservedSWFCCrestPixelPicks':TEST.tolist(),
'stationCount':len(results),'bridgeFitMedianRMSEPx':float(np.median([x['bridgeFitRMSEPx'] for x in results])),
'candidateCrestRMSEPxRange':summary,'geographicBetterSampleCount':sum(x['geographic']['reservedCrestEndpointRMSEPx']<x['old-aligned']['reservedCrestEndpointRMSEPx'] for x in results),
'details':results,'limits':'Image is historical and foggy. Bridge pylon locus from approximate map center/span and design height; deck level inferred; manual picks ±2–4 pixels. Camera center and floor 118/119 uncertain. Fit ONLY bridge with variable camera yaw/pitch/roll/focal and fixed candidate station, reserve SWFC crest. Initial angular cross-check, not independent precise reconstruction, not surveyed/pinhole-certified. Do not use as proof of exact tower mesh.'}
(D/'bridge-calibrated-roof-check-public.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ['stationCount','bridgeFitMedianRMSEPx','candidateCrestRMSEPxRange','geographicBetterSampleCount']},indent=2))
