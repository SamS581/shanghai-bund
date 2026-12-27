"""Measured stairwall feature bounds using source-only sign/vent/door corners.
Refine vertical wall plane by direct reprojecting control corners between
training images; keep prior triangulated depth prior. Whole near-field reserves
64/66/70 excluded. Source coordinates annotated in 900x600 preview, converted
to native 1800x1200."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.optimize import least_squares
O=Path('journey-expansion-1493/signal-near-rail-1967');frames=json.load(open(O/'wall-detail-camera-frames-private.json'));prior=np.load(O/'stairwall-plane-private.npz');normal=prior['planeNormalXZ'];off=float(prior['planeD']);p0=np.arctan2(normal[1],normal[0])
# actual source67 rectangles ordered TL,TR,BR,BL; view68 &65 corresponding corners.
controls={
 'black sign 12':{67:[[338,329],[399,341],[399,369],[338,358]],68:[[352,305],[399,325],[400,350],[355,331]],65:[[690,309],[758,305],[749,340],[685,345]]},
 'white safety sign':{67:[[308,329],[337,337],[338,358],[308,352]],68:[[333,304],[352,310],[355,331],[333,323]]},
 'silver vent left':{67:[[430,352],[506,368],[503,411],[430,398]],68:[[421,339],[481,363],[480,404],[422,379]]},
 'silver vent right':{67:[[506,368],[574,380],[567,424],[503,411]],68:[[481,363],[540,388],[534,430],[480,404]]},
 'green patterned door':{67:[[646,395],[771,417],[745,502],[624,482]],68:[[602,414],[731,467],[698,558],[580,504]]},
 'brass door plaque':{67:[[703,389],[738,395],[735,405],[701,399]],68:[[652,419],[688,434],[687,445],[650,432]]},
}
# Corner marking precision is ~1–3 preview pixels (native 2–6).
def rays(i,xy):
 q=frames[str(i)];A=np.array(q['frame']);C=np.array(q['C']);F=q['F'];xy=np.asarray(xy)*2
 vec=np.c_[(xy[:,0]+.5-q['W']/2)/F,(xy[:,1]+.5-q['H']/2)/F,np.ones(len(xy))]@A
 return C,vec
def points(theta,d,i,xy):
 n=np.array([np.cos(theta),np.sin(theta)]);C,v=rays(i,xy);t=(d-C[[0,2]]@n)/(v[:,[0,2]]@n);return C+t[:,None]*v
def project(i,X):
 q=frames[str(i)];A=np.array(q['frame']);C=np.array(q['C']);v=(X-C)@A.T;return (v[:,:2]/v[:,2,None]*q['F']+[q['W']/2-.5,q['H']/2-.5])/2
# fit sign/vent corners across 67->68; doors lower plane could be recessed, validation only.
fitnames=['black sign 12','silver vent left','silver vent right']
def residual(p):
 e=[]
 for name in fitnames:
  q=controls[name];X=points(p[0],p[1],67,q[67]);e.extend((project(68,X)-q[68]).ravel())
 # preserve the triangulated supporting wall plane near its robust fit
 return np.r_[e,(p[0]-p0)*40,(p[1]-off)*1.4]
fit=least_squares(residual,[p0,off],bounds=([p0-.045,off-25],[p0+.045,off+25]),loss='soft_l1',f_scale=2,max_nfev=100)
n=np.array([np.cos(fit.x[0]),np.sin(fit.x[0])]);d=fit.x[1];P=prior['world'][prior['inlier']]
old=np.abs(P[:,[0,2]]@normal-off);new=np.abs(P[:,[0,2]]@n-d)
# reject wildly displaced plane; original metric depth remains required.
if np.median(new)>.16:theta,d=p0,off;n=normal;chosen=False
else:theta=fit.x[0];chosen=True
report=[];obj={}
for name,marks in controls.items():
 X=points(theta,d,67,marks[67]);metrics=[]
 for i,mark in marks.items():
  if i==67:continue
  pred=project(i,X);e=np.linalg.norm((pred-np.array(mark))*2,axis=1);metrics.append({'trainingRow':i,'medianNativeCornerErrorPixels':float(np.median(e)),'maxNativeCornerErrorPixels':float(e.max())})
 # Rectify actual native source photo to dimensions proportional to physical measured quad.
 width=(np.linalg.norm(X[1]-X[0])+np.linalg.norm(X[2]-X[3]))/2;height=(np.linalg.norm(X[3]-X[0])+np.linalg.norm(X[2]-X[1]))/2
 report.append({'fixture':name,'widthMeters':float(width),'heightMeters':float(height),'trainingProjectionChecks':metrics,'sourceCornersPreview':marks[67]})
 obj[name]={'worldCorners':X.tolist(),'sourceCornersNative':(np.array(marks[67])*2).tolist(),'widthMeters':float(width),'heightMeters':float(height)}
(O/'stairwall-fixture-corners-private.json').write_text(json.dumps(obj,indent=2))
rep={'usedDirectRefinement':chosen,'verticalPlaneNormalXZ':n.tolist(),'planeOffset':float(d),'triangulatedMedianResidualPriorM':float(np.median(old)),'triangulatedMedianResidualCandidateM':float(np.median(new)),'fixtures':report,'limits':'Training-only manual corner annotations constrained by independently triangulated vertical plane; doors/plaques may be slightly recessed. Accuracy measured on training camera projections; complete near-field holdout images excluded.'}
(O/'stairwall-fixture-corners-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='fixtures'});print([(q['fixture'],round(q['widthMeters'],2),round(q['heightMeters'],2),[(m['trainingRow'],round(m['medianNativeCornerErrorPixels'],1))for m in q['trainingProjectionChecks']])for q in report])
