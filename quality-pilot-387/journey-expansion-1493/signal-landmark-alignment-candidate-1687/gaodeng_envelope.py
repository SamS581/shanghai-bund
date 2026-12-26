"""Independent OSM identity-correct Gaodeng physical envelope (not Waldorf).
Source-only three roof eave corners and six-node mapped footprint. 
"""
import xml.etree.ElementTree as E,json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;J=O.parent
root=E.parse(J/'map/journey-corridor.osm').getroot();o=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];ns={n.get('id'):[(float(n.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(n.get('lat')))*o['metersPerDegLat']]for n in root.findall('node')}
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);fplan=f[[0,2]];fplan/=np.linalg.norm(fplan)
def proj(i,xyz):
 q=np.asarray(xyz)-C[i];de=q@f;return np.stack([449.5+600*(q@r)/de,299.5-600*(q@u)/de],axis=-1)
w=next(w for w in root.findall('way')if w.get('id')=='378107238');p=np.array([ns[n.get('ref')]for n in w.findall('nd')][:-1])
ob=json.load(open(O/'manual-feature-observations-private.json'))['points'];keys=['Waldorf_left_eave','Waldorf_near_eave','Waldorf_right_eave'];tr=[63,65,67,69];rs=[62,70]
# Ground footprint shape preserved; roof trace approximated as vertical extrusion of map. 
# Compare two chamfer corner hypotheses for left (4,5), and near (2,3). 
def poly(a):
 shift=r[[0,2]]*a[0]+fplan*a[1]
 return p+shift
def points(a,indices):
 q=poly(a)[indices];return np.c_[q[:,0],np.full(len(q),a[2]),q[:,1]]
def errors(a,ids,idx):
 Q=points(a,idx)
 return np.array([proj(i,Q)-np.array([ob[k][str(i)]for k in keys])for i in ids])
alternatives=[]
for left in [4,5]:
 for near in [2,3]:
  idx=[left,near,1]
  for freeDepth in [False,True]:
   l=[-14,-8 if freeDepth else -.00001,48];h=[14,8 if freeDepth else .00001,78]
   fit=least_squares(lambda a:np.r_[errors(a,tr,idx).ravel(),a[0]*.15,a[1]*.5,(a[2]-60)*.15],[8,0,61],bounds=(l,h),loss='soft_l1',f_scale=2).x
   t=np.linalg.norm(errors(fit,tr,idx),axis=2);rr=np.linalg.norm(errors(fit,rs,idx),axis=2)
   a0=[0,0,fit[2]];raw=np.linalg.norm(errors(a0,rs,idx),axis=2)
   alt={'cornerIndices':idx,'freeDepth':freeDepth,'lateralShiftM':float(fit[0]),'depthShiftM':float(fit[1]),'eaveTopLocalY':float(fit[2]),'translationXZ':(poly(fit)[0]-p[0]).tolist(),'trainMedianPx':float(np.median(t)),'trainMeanPx':float(t.mean()),'reserveMedianPx':float(np.median(rr)),'reserveMeanPx':float(rr.mean()),'reserveByCameraMeanPx':{str(i):float(rr[j].mean())for j,i in enumerate(rs)},'untranslatedSameHeightReserveMeanPx':float(raw.mean()),'fitParams':fit.tolist()}
   alternatives.append(alt)
   print(alt)
# Selection based solely on training residual, prefer depth-fixed nearby footprint; reserve is diagnostic.
fixed=min([a for a in alternatives if not a['freeDepth']],key=lambda a:a['trainMeanPx'])
free=min([a for a in alternatives if a['freeDepth']],key=lambda a:a['trainMeanPx'])
sel=fixed if fixed['trainMeanPx'] <= free['trainMeanPx']*1.2 else free
A=np.array(sel['fitParams']);qq=poly(A);Q=points(A,sel['cornerIndices'])
out={'identity':'Gaodeng Financial Building (高登金融大厦), OSM way 378107238 (16 listed building levels; no height tag in the local OSM XML); Overture 52m source supplied by parent; not Waldorf Astoria.','mappedFootprintXZ':p.tolist(),'candidateFootprintXZ':qq.tolist(),'buildingEaveTopYLocal':float(A[2]),'mappedBuildingHeightMNotEqualAbsoluteLocalY':52.0,'baseYInferred':-3.4,'heightAboveInferredBaseM':float(A[2]+3.4),'selection':sel,'trainingFittedAlternatives':alternatives,'limits':'Mapped 6-node base outline used as approximate roof outline; actual source-linked roof eave likely has small cornice overhang and geometry asymmetry. Relative height from inferred ground is not survey-certified; discrepancy with mapped estimated ~52–56m warrants source-height audit. Exact raw triangulation depth uncertain by 19–32m, so bound translation, preserve footprint orientation/depth and require actual visual validation before selecting.'}
(O/'gaodeng-envelope-public.json').write_text(json.dumps(out,indent=2))
for i in tr+rs:
 im=Image.open(J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg');dr=ImageDraw.Draw(im)
 for vv,color in [(p,'red'),(qq,'lime')]:
  P=np.c_[vv[:,0],np.full(len(vv),A[2]),vv[:,1]];z=proj(i,P);dr.line([tuple(x)for x in list(z)+[z[0]]],fill=color,width=2)
  # lower projected vertical lines indicative only; base occluded (do not select by lower area)
  z0=proj(i,np.c_[vv[:,0],np.full(len(vv),-3.4),vv[:,1]])
  for j in range(len(z)):dr.line([tuple(z[j]),tuple(z0[j])],fill=color,width=1)
 for k in keys:
  x,y=ob[k][str(i)];dr.ellipse((x-3,y-3,x+3,y+3),outline='yellow',width=2)
 im.crop((580,0,900,270)).save(O/f'gaodeng-source{i}-overlay-private.jpg',quality=94)
print('selected',sel)
