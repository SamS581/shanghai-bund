"""Audit historical photo metadata against approximate 118F candidate envelope.
Nothing is a surveyed camera pose. Distinct panorama sources not valid pinhole projections.
"""
from pathlib import Path
import json,numpy as np,math
from PIL import Image
D=Path(__file__).resolve().parent;r=np.load(D/'shanghai-118f-nav-candidate.npz')
poly=r['outer_boundary'];core=r['inner_boundary'];Y=float(r['walk_floor_y'])
G=json.load(open(D.parent/'journey-map-plan-1493-public.json'));g=G['originWGS84']
def ll(xz):return [g['lat']-xz[1]/g['metersPerDegLat'],g['lon']+xz[0]/g['metersPerDegLon']]
def xz(lat,lon):return np.array([(lon-g['lon'])*g['metersPerDegLon'],(g['lat']-lat)*g['metersPerDegLat']])
def winding(p,q):
 a=p-q;b=np.roll(p,-1,axis=0)-q
 return bool(abs(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],np.einsum('ij,ij->i',a,b)).sum())>3)
def dist(p,q):
 a=p;b=np.roll(p,-1,axis=0);d=b-a;t=np.clip(np.einsum('ij,ij->i',d,q-a)/np.einsum('ij,ij->i',d,d),0,1);return float(np.linalg.norm(q-(a+d*t[:,None]),axis=1).min())
def bearing(p,q):return math.degrees(math.atan2(q[0]-p[0],p[1]-q[1]))%360
def relangle(p,q):return (q-p+180)%360-180
R=json.load(open(D/'high-elevation-reference-public.json'))
obs={
'fredlyfish-1':'SW historic city toward Bund south, visually dense urban morphology. Single portrait, steep downward.',
'fredlyfish-3':'SE urban blocks; EXIF altitude 587.06m contradicts caption 118F and must not be used as height.',
'fredlyfish-4':'NE, directly down toward real SWFC roof; trapezoid aperture open, narrow raised roof and secondary glass-capped sky bridge across bottom of aperture; sloped vertically striped low-iron facade; source shows huge parallax from roof to street.',
'fredlyfish-5':'N, Jin Mao real stepped cream/silver tiered rooftop and spire below eye height, Century Avenue crossroad/park below; right portion SWFC. Single portrait.',
'fredlyfish-6':'SE panoramically broad urban morphology; use skyline context and no exact camera claim.',
'fredlyfish-7':'Stitched wide urban river view. Pearl Tower, convention center, near Pudong high-rises, dense Puxi skyline, real river bend and haze. Metadata heading 16.26° is not a single pinhole axis.',
'fredlyfish-9':'Stitched 118F ring interior, repeated vertical metal frames, dark reflecting stone floor, shallow pale sill and slim single handrail, visitors silhouetted; use geometry/lighting reference not panoramic projection.',
'cotopaxi-nw':'NW direct view, Pearl tower below, Huangpu River curves west across Bund waterfront, Suzhou Creek junction and historical built context, roof shapes of near Pudong blocks. Single image, haze; camera GPS outside old approximate envelope.',
'gg001213-south':'Caption claims floor 118, actual lettering unmistakably reads 119F / 552M. Use dated 119F southern view and signage evidence only, not 118F camera.'}
meta=[]
for e in R:
 f=D/'reference-private'/(e['key']+'.jpg'); im=Image.open(f);gps=im.getexif().get_ifd(34853)
 v={'key':e['key'],'sourcePage':e['sourcePage'],'license':e['license'],'licenseURL':e['licenseURL'],'observation':obs[e['key']]}
 if 2 in gps:
  lat,lon=[float(p[0])+float(p[1])/60+float(p[2])/3600 for p in [gps[2],gps[4]]];q=xz(lat,lon)
  v.update({'cameraLatLonEXIF':[lat,lon],'cameraXZFromGPS':q.tolist(),'EXIFAltitudeMAboveSeaLevel':float(gps[6]),'EXIFHeadingDegreesTrue':float(gps[17]),'EXIFHorizontalAccuracyM':float(gps[31]) if 31 in gps else None,'candidateOuterBoundaryDistanceM':dist(poly,q),'insideCandidateOuter':winding(poly,q),'insideEstimatedCore':winding(core,q),'cameraFitStatus':'uncalibrated metadata only'})
 else:v['cameraFitStatus']='no GPS; actual window label 119F'
 meta.append(v)
# Landmark anchors from Overture mapped points, or independently measured Pearl tower axis.
# Heights nominal over ground; project-local ground datum -3.43m.
LM=[
('Oriental Pearl antenna','1546 tower axis',870.7398954989,-250.8476211769,468,'actual measured tower geometry available'),
('Jin Mao Tower spire','Overture cb5b6f14-ce36-487a-972f-20b3dbe3991e',*xz(31.2372504,121.5014196994733),420.5,'tagged height; verify actual measured spire position'),
('Shanghai World Financial Center roof','Overture 119c8e0e-bd88-4f46-bf99-8559cc7b23ac',*xz(31.2365768,121.50304055090878),492,'tagged height; aperture lower bridge 439m, upper 474m/55m skywalk according to official operator'),
('IFC South/phase II mapped building','Overture 5c095d0e-ec78-4cdd-95d6-cccccc2488b5',*xz(31.2390806,121.49779828510273),259.9,'mapped building name/height; exact roof vertex not survey'),
('HSBC Bank building','Overture 676a3b23-bbd5-465b-af86-4b44f7f0312e',*xz(31.23860125,121.49682277511738),249.9,'mapped height and point'),
('Waibaidu Bridge road center','Overture fc76d2c5-6bf0-4c8e-82b1-0660a3369c06',*xz(31.24529076,121.48573303),8,'estimated road level; truss dimensions separate'),
]
C=poly.mean(0);LMR=[]
for n,s,x,z,h,lim in LM:
 q=np.array([x,z]);rangeM=float(np.linalg.norm(q-C));y=h-3.43; LMR.append({'name':n,'source':s,'anchorWorldXYZ':[x,y,z],'bearingDegreesTrueFromDeckCenter':bearing(C,q),'horizontalRangeM':rangeM,'angleBelowEyeHorizonDeg':math.degrees(math.atan2(Y+1.65-y,rangeM)),'limits':lim})
# For selected metadata use target bearings only to quantify initial uncertainty; EXIF pointing and composition can differ.
for e in meta:
 if e['key'] not in ('fredlyfish-4','fredlyfish-5','cotopaxi-nw'):continue
 target=LMR[{'fredlyfish-4':2,'fredlyfish-5':1,'cotopaxi-nw':0}[e['key']]]
 q=np.array(target['anchorWorldXYZ'])[[0,2]]; p=np.array(e['cameraXZFromGPS'])
 e['landmarkBearingFromRecordedGPS']=bearing(p,q);e['headingMinusLandmarkBearingDeg']=relangle(e['landmarkBearingFromRecordedGPS'],e['EXIFHeadingDegreesTrue']);e['bearingNote']='Image not necessarily aimed at landmark centroid; difference not pose residual.'
report={'cameraAudit':meta,'knownLandmarkTargets':LMR,'sourceFacts':{'swfcOfficialOperator':'https://swfc-shanghai.com/pdf/swfc_project_brochure_cn.pdf','swfcOtis':'https://www.otis.com/en-QA/our-company/global-projects/project-showcase/shanghai-world-financial-center','towerOfficial':'https://en.shanghaitower.com/news_1/7.html'},'limits':'All image observations historical 2016–17; existing buildings/capture/current scene are 2026. GPS may be wrong, especially indoor at height; no calibrated media integrated. No own-tower exterior camera moves or projection implied.'}
(D/'high-elevation-audit-public.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'verifiedOriginals':sum(e['status']=='original verified' for e in R),'gps':sum('insideCandidateOuter' in e for e in meta),'outside':sum(e.get('insideCandidateOuter')==False for e in meta),'landmarks':LMR},indent=2))
