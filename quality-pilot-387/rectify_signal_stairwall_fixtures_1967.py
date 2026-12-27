"""Rectify actual sign, vent and door materials from authorized native photos.
Geometry uses the fitted wall; potentially recessed door/fixtures only get a
separate offset when direct training-view correspondence improves. No reserve
photo pixels consumed; unreadable source text is preserved, not fabricated."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.optimize import minimize_scalar
O=Path('journey-expansion-1493/signal-near-rail-1967');frames=json.load(open(O/'wall-detail-camera-frames-private.json'));prior=json.load(open(O/'stairwall-fixture-corners-public.json'));src=json.load(open(O/'stairwall-fixture-corners-private.json'));n=np.array(prior['verticalPlaneNormalXZ']);d=prior['planeOffset'];im=cv2.imread(str(O/'wall-view67-private.jpg'))
obs68={'black sign 12':[[352,305],[399,325],[400,350],[355,331]],'white safety sign':[[333,304],[352,310],[355,331],[333,323]],'silver vent left':[[421,339],[481,363],[480,404],[422,379]],'silver vent right':[[481,363],[540,388],[534,430],[480,404]],'green patterned door':[[602,414],[731,467],[698,558],[580,504]],'brass door plaque':[[652,419],[688,434],[687,445],[650,432]]}
q=frames['67'];A=np.array(q['frame']);C=np.array(q['C']);F=q['F'];q2=frames['68'];A2=np.array(q2['frame']);C2=np.array(q2['C']);F2=q2['F']
report=[];res={}
for name,spec in src.items():
 pts=np.array(spec['sourceCornersNative']);r=np.c_[(pts[:,0]+.5-q['W']/2)/F,(pts[:,1]+.5-q['H']/2)/F,np.ones(len(pts))]@A
 def corners(offset):
  t=(d+offset-C[[0,2]]@n)/(r[:,[0,2]]@n);return C+t[:,None]*r
 def error(offset):
  X=corners(offset);v=(X-C2)@A2.T;pred=v[:,:2]/v[:,2,None]*F2+[q2['W']/2-.5,q2['H']/2-.5];return np.linalg.norm(pred-np.array(obs68[name])*2,axis=1)
 priorErr=error(0.);opt=minimize_scalar(lambda a:np.mean(np.minimum(error(a),30)**2),bounds=(-.4,.25),method='bounded');offset=float(opt.x);newErr=error(offset)
 # A fixture-specific recess is justified only with improved direct training projection,
 # physically plausible offset and acceptable corner precision. Do not force a poor door fit.
 choose=(np.median(newErr)<np.median(priorErr)*.8)&(np.median(newErr)<12)&(abs(offset)<.34)
 if not choose:offset=0;newErr=priorErr
 # Reliable signs/vents, uncertain door/plaque omitted from candidate unless reprojected.
 qualifies=np.median(newErr)<12
 X=corners(offset);width=(np.linalg.norm(X[1]-X[0])+np.linalg.norm(X[2]-X[3]))/2;height=(np.linalg.norm(X[3]-X[0])+np.linalg.norm(X[2]-X[1]))/2
 # Native source detail; output upscale bounded, no image enhancement fabrication.
 W=min(1024,max(160,int(width*250)));H=max(100,round(W*height/width));target=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],np.float32);T=cv2.getPerspectiveTransform(pts.astype(np.float32),target);texture=cv2.warpPerspective(im,T,(W,H),flags=cv2.INTER_LANCZOS4)
 path=f"stairwall-{name.replace(' ','-')}-rectified-private.png";cv2.imwrite(str(O/path),texture)
 qrow={'fixture':name,'acceptedForTrial':bool(qualifies),'selectedOffsetMeters':offset,'training68MedianNativePixelsBefore':float(np.median(priorErr)),'training68MedianNativePixelsAfter':float(np.median(newErr)),'widthMeters':float(width),'heightMeters':float(height),'textureDimensions':[W,H]}
 if 'vent' in name:
  g=cv2.cvtColor(texture,cv2.COLOR_BGR2GRAY).astype(float);signal=np.median(g[int(.12*H):int(.9*H),int(.15*W):int(.85*W)],axis=1);low=cv2.GaussianBlur(signal.reshape(-1,1),(1,0),2.5).ravel()if False else np.convolve(signal,np.ones(13)/13,mode='same');s=signal-low;s=s[10:-10];a=np.correlate(s-s.mean(),s-s.mean(),mode='full')[len(s)-1:];lags=np.arange(4,min(32,len(a)//3));peak=lags[np.argmax(a[lags])] if len(lags) else 0
  qrow['candidateLouverPitchMeters']=float(peak/H*height)if peak else None;qrow['autocorrelationRelativeStrength']=float(a[peak]/a[0])if peak and a[0] else None
 report.append(qrow);res[name]={**qrow,'worldCorners':X.tolist(),'texture':path}
(O/'stairwall-rectified-fixtures-private.json').write_text(json.dumps(res,indent=2));(O/'stairwall-rectified-fixtures-public.json').write_text(json.dumps({'fixtures':report,'limits':'Native training source photo warp to world-measured rectangle. Offset inferred only when independent training view alignment supports it. No generated text or hidden fixture invention.'},indent=2));print([(q['fixture'],q['acceptedForTrial'],round(q['selectedOffsetMeters'],3),round(q['training68MedianNativePixelsAfter'],1),q.get('candidateLouverPitchMeters'))for q in report])
