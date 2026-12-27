"""Use the original same-camera owner-authorized night photo color, not
an older geometry-derived alpha mask. Register front portal and roof
corners on separate training images only, preserving exact CP959 mesh."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958')
cams=json.load(open(O/'east-mode-corrected-cameras-private.json'))
D=np.load(O/'east-swfc-aperture-area-fit-private.npz');p=D['outer'];Q=D['portal'];X,Z,phi,d,kt,ex,thick=p;lo,hi,bw,tw,off=Q
def K(h):
 base=kt+(d-kt)*(1-np.clip(h/492,0,1)**ex);t=np.clip((h-382)/75,0,1);t=t*t*(3-2*t);return max(1.,base*(1-(1-thick)*t))
def world(u,v,h):return np.array([X+u*np.cos(phi)-v*np.sin(phi),h,Z+u*np.sin(phi)+v*np.cos(phi)])
# Front roof corners, actual inner portal top corners, lower corners. Some
# lower-left corners are partly obscured by the gold tower: mark uncertainty.
marks={
 'owner-night-00':([[820,521],[841,519],[822,529],[840,527],[824,540],[837,540]],562),
 'owner-night-02':([[681,615],[707,612],[683,622],[707,620],[686,637],[705,635]],649),
 'owner-night-04':([[872,544],[901,540],[874,552],[901,549],[877,568],[897,564]],585),
 'owner-night-05':([[875,502],[914,497],[877,510],[914,508],[880,535],[910,532]],552),
 'owner-night-06':([[927,533],[970,527],[931,542],[966,538],[934,568],[962,564]],590)}
report=[];out={}
for name,(T,maxY) in marks.items():
 q=cams[name];R=np.array(q['frameMap']);C=np.array(q['originMap']);K0=np.array(q['K']);T=np.array(T,float)
 # Long front face is determined by actual camera side, not source image.
 front=int(np.sign((C-np.array([X,0,Z]))@np.array([-np.sin(phi),0,np.cos(phi)])))
 assert front
 sets=[np.array([world(u,front*K(h),h) for u in [off-w/2,off+w/2]]) for h,w,off in [(492,2*(d-K(492)),0),(hi,tw,off),(lo,bw,off)]]
 P=[]
 for a in sets:
  z=(a-C)@R.T;uv=z[:,:2]/z[:,2,None]*[K0[0,0],K0[1,1]]+[K0[0,2],K0[1,2]];P.extend(uv[np.argsort(uv[:,0])])
 P=np.array(P);center=P.mean(0);scale=np.mean(np.linalg.norm(P-center,axis=1));A=(P-center)/scale;Tcenter=T.mean(0);Tscale=np.mean(np.linalg.norm(T-Tcenter,axis=1));B=(T-Tcenter)/Tscale
 # Affine map is robust where some bottom corners are obscured. Compare
 # to homography only when independently withheld one-control error improves.
 def fit(ids,type):
  if type=='affine':
   M=np.linalg.lstsq(np.c_[A[ids],np.ones(len(ids))],B[ids],rcond=None)[0].T;M=np.vstack([M,[0,0,1]])
  else:
   M=cv2.findHomography(A[ids],B[ids],0)[0]
  return M
 def project(M,a):
  z=np.c_[a,np.ones(len(a))]@M.T;return z[:,:2]/z[:,2,None]
 types=[]
 for typ in ['affine','homography']:
  E=[]
  for k in range(6):
   ids=np.delete(np.arange(6),k);M=fit(ids,typ);E.append(float(np.linalg.norm(project(M,A[k:k+1])[0]-B[k])*Tscale))
  M=fit(np.arange(6),typ);train=np.linalg.norm(project(M,A)-B,axis=1)*Tscale;types.append((typ,M,E,train))
 typ,M,E,train=min(types,key=lambda a:np.median(a[2]) + (0.8 if a[0]=='homography' else 0))
 # Map in original preview pixel coordinates.
 fromSrc=np.array([[1/scale,0,-center[0]/scale],[0,1/scale,-center[1]/scale],[0,0,1]])
 toDst=np.array([[Tscale,0,Tcenter[0]],[0,Tscale,Tcenter[1]],[0,0,1]])
 H=toDst@M@fromSrc;H/=H[2,2]
 out[name]={'sourceOriginal':f'{name}-native-private.png','sourcePreview':f'{name}-preview-private.png','previewDimensions':q['dimensions'],'imageTransform':H.tolist(),'trainingControls':T.tolist(),'projectedControls':P.tolist(),'maximumY':maxY,'mode':typ,'portalPolygon':T[[2,3,5,4]].tolist(),'front':front}
 report.append({'source':name,'mode':typ,'independentControlMedianPx':float(np.median(E)),'trainingControlMedianPx':float(np.median(train)),'priorNativeControlMedianPx':float(np.median(np.linalg.norm(P-T,axis=1))),'controls':6,'occludedLowerCornersApproximate':True})
 # Actual training photo and corrected wire geometry overlay for inspection.
 im=cv2.imread(str(O/'mode-original-night-private'/out[name]['sourcePreview']));mesh=np.load(O/'east-swfc-refined-geometry-private.npz')['points'];u=(mesh-C)@R.T;xy=u[:,:2]/u[:,2,None]*[K0[0,0],K0[1,1]]+[K0[0,2],K0[1,2]];pr=np.c_[xy,np.ones(len(xy))]@H.T;pr=pr[:,:2]/pr[:,2,None];hull=cv2.convexHull(np.int32(np.rint(pr)));cv2.polylines(im,[hull],True,(30,230,40),1)
 for j,(a,b) in enumerate(zip(T,project(M,A)*Tscale+Tcenter)):
  cv2.circle(im,tuple(np.int32(a)),2,(0,10,255),-1);cv2.circle(im,tuple(np.int32(b)),1,(250,250,0),-1)
 x=int(T[:,0].min()-18);y=int(T[:,1].min()-12);xx=int(T[:,0].max()+22);yy=min(maxY+5,im.shape[0]);cv2.imwrite(str(O/f'{name}-SWFC-original-aligned-private.png'),im[y:yy,x:xx])
(O/'east-swfc-original-night-source-alignment-private.json').write_text(json.dumps(out,indent=2));(O/'east-swfc-original-night-source-alignment-public.json').write_text(json.dumps({'limits':'Five owner original source photo matches from old masked training views. Manual front roof and portal control annotation from original full-color photos; locally registered UV lookup only, no reserve image used and exact CP959 geometry unchanged. Occluded bottom corners approximate, cross-control validation not whole-photo validation.','rows':report},indent=2));print(report)
