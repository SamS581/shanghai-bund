"""Independently inspect four whole appearance reserve source photos.
Fixed candidate geometry and map-axis baseline; camera poses are provisional.
No fitting or correction from reserve observations. Geometry-only evidence."""
import numpy as np,json,math
from pathlib import Path
D=Path(__file__).resolve().parent;P=D.parent
# Selected IDs predeclared appearance reserves; picks at 800x650 rectified
# perspective images with look-at [153,16,500], f=410.
obs={
'1145270468501751':{'mastTip':[432,69],'crossbar':[435,95],'crown':[437,152],'upperBand':[437,181],'middleBand':[437,237],'lowerBand':[438,310],'basePlatform':[441,401]},
'1112185375156197':{'mastTip':[439,110],'crossbar':[437,135],'crown':[441,191],'upperBand':[441,218],'middleBand':[442,266],'lowerBand':[443,331],'basePlatform':[445,405]},
'2248926842645933':{'mastTip':[424,149],'crossbar':[427,170],'crown':[427,220],'upperBand':[428,239],'middleBand':[429,283],'lowerBand':[429,333],'basePlatform':[430,397]},
'1778329123243485':{'mastTip':[421,171],'crossbar':[422,188],'crown':[422,234],'upperBand':[422,254],'middleBand':[423,290],'lowerBand':[423,336],'basePlatform':[425,394]}}
a=json.load(open(D/'gutzlaff-signal-public.json'));q=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));rows={x['id']:x for x in q};M=a['measuredFeatures'];axis=np.array(a['axisXZ']);old=np.mean(np.array(a['mapFootprintXZ']),axis=0)
F=410.;W,H=800,650
def unit(a):return a/np.linalg.norm(a)
def project(C,Q):
 f=unit(np.array([153.,16.,500.])-C);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);d=Q-C
 return np.array([F*(d@r)/(d@f)+W/2-.5,H/2-F*(d@u)/(d@f)-.5])
out=[];allnew=[];allold=[];coords=[]
for k,v in obs.items():
 s=rows[k];assert s['role']=='appearance-reserve';C=np.array(s['candidateCameraLocalM']);r0=[];r1=[];ps=[]
 for name,xy in v.items():
  Q=np.array(M[name]['xyz']);p0=Q.copy();p0[[0,2]]=old;p1=Q.copy();p1[[0,2]]=axis
  a0=project(C,p0);a1=project(C,p1);err0=float(np.linalg.norm(a0-xy));err1=float(np.linalg.norm(a1-xy));r0.append(err0);r1.append(err1);ps.append({'feature':name,'observed':xy,'old':a0.tolist(),'new':a1.tolist()})
 allnew+=r1;allold+=r0;out.append({'featureCount':len(v),'oldMedianPx':float(np.median(r0)),'newMedianPx':float(np.median(r1))});coords.append(ps)
rep={'wholeAppearanceReservePhotos':len(out),'features':len(allnew),'resolution':[W,H],'oldMedianPx':float(np.median(allold)),'newMedianPx':float(np.median(allnew)),'rows':out,'limits':'No holdout-derived parameter changes. Manual picks approximate; original candidate reserve poses were not independently refined and baseline is the old map rectangle centroid with same measured feature heights; geometry-only image projection, not actual rendered appearance.'}
(D/'signal-reserve-1590-public.json').write_text(json.dumps(rep,indent=2));(D/'signal-reserve-1590-picks-private.json').write_text(json.dumps({'picks':coords},indent=2));print(rep)
