"""Training-only landmark upper silhouettes with object-wide robust depth fits.
This seeds a coherent continuous facade/structural skin, not independent noisy
pixel cells. Rectangles are conservative training-image visible upper bounds;
sky mask removes silhouette exterior. Occluded lower areas are not invented.
"""
import numpy as np,cv2,json
from dense_signal_east_planesweep_1958 import O,C,A,W,H,F,cx,cy,load
from scipy.optimize import least_squares
specs={53:{'Shanghai Tower upper':(877,174,929,390),'Oriental Pearl upper':(309,215,350,470),'SWFC upper':(814,300,859,388),'green high upper':(584,363,653,432),'bright green building':(668,385,718,530),'gold building':(740,367,801,530)},77:{'Shanghai Tower upper':(824,175,872,390),'Oriental Pearl upper':(238,220,282,465),'SWFC upper':(777,304,814,388),'green high upper':(523,368,577,430),'bright green building':(587,391,635,529),'gold building':(651,370,712,529)}}
report=[]
for r,boxes in specs.items():
 d=np.load(O/f'east-native-surface{r}-private.npz');z=(d['position']-C[r])@A[2];uv=d['uv'];x=uv[:,0]*W-.5;y=(1-uv[:,1])*H-.5
 raw=np.load(O/f'dense-ref{r}-private.npz')['skyline'];mask=np.zeros((H,W),bool);mask[:raw.shape[0]]=raw
 for name,(x0,y0,x1,y1) in boxes.items():
  s=(x>=x0)&(x<x1)&(y>=y0)&(y<y1)&d['observed'];X=x[s];Y=y[s];Z=z[s];T=800/Z;Xc=(x0+x1)/2;Yc=(y0+y1)/2
  B=np.c_[np.ones(len(X)),(X-Xc)/50,(Y-Yc)/150];med=np.median(T)
  # Constrained robust surface profile: smooth horizontal facade depth and mild taper with height.
  weight=np.where(d['supported'][s],1.4,1.)
  fit=least_squares(lambda p:np.r_[(B@p-T)*np.sqrt(weight),.10*p[1],.25*p[2]], [med,0,0],bounds=([med*.75,-.5,-.25],[med*1.25,.5,.25]),loss='soft_l1',f_scale=.04,max_nfev=50)
  a=fit.x;err=np.abs(B@a-T)/T;usable=err<.075
  m=np.zeros((H,W),bool);m[y0:y1,x0:x1]=mask[y0:y1,x0:x1];yy,xx=np.nonzero(m)
  pred=800/(a[0]+a[1]*(xx-Xc)/50+a[2]*(yy-Yc)/150)
  report.append({'trainingRow':r,'landmark':name,'sourceVisibleMaskPixels':int(m.sum()),'observedStereoAnchors':int(s.sum()),'robustMedianDepthM':float(np.median(pred)),'medianRelativeDepthResidual':float(np.median(err)),'within7_5Percent':int(usable.sum()),'parameters':a.tolist(),'sourceBox':[x0,y0,x1,y1]})
  np.savez_compressed(O/f'landmark-{r}-{name.replace(" ","-")}-private.npz',x=xx,y=yy,z=pred,parameters=a)
(O/'east-landmark-plane-fits-public.json').write_text(json.dumps({'limits':'Training-only robust depth profile over conservative upper landmark masks. Not final geometry or independently validated; aperture and lower occlusion need refinement.','fits':report},indent=2))
print([(q['trainingRow'],q['landmark'],round(q['medianRelativeDepthResidual']*100,2))for q in report])
