"""Fit local source-only per-scanline silhouette registration using actual
training alpha. This is UV lookup correction, never camera or geometry fitting.
Keep candidates independent of whole-mode reserves."""
import json,cv2,numpy as np
from pathlib import Path
from scipy.ndimage import median_filter,gaussian_filter1d
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958')
cams=json.load(open(O/'east-mode-corrected-cameras-private.json'));init=json.load(open(O/'east-two-tower-mode-local-texture-registration-private.json'))
ps={'tower':np.load(O/'east-shanghai-tower-refined-geometry-private.npz')['points'].reshape(-1,3),'swfc':np.load(O/'east-swfc-refined-geometry-private.npz')['points']}
out={};report=[]
for name,rr in init.items():
 q=cams[name];K=np.array(q['K']);R=np.array(q['frameMap']);C=np.array(q['originMap']);raw=cv2.imread(str(O/f"mode-{q['mode']}-sources-private"/q['color']),-1);H,W=raw.shape[:2]
 alpha=raw[:,:,3]>155;out[name]={}
 for lab,P in ps.items():
  shift=np.array(rr[lab]['shiftPixels']);co=(P-C)@R.T;xy=co[:,:2]/co[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]+shift
  hull=cv2.convexHull(np.int32(np.rint(xy))).reshape(-1,2);mask=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(mask,hull,1)
  top=max(int(hull[:,1].min())+4,0);bottom=min(rr[lab]['maximumSourceY']-3,int(hull[:,1].max())-2,H-1)
  rawfit=[];lastCenter=None;lastWidth=None
  for y in range(top,bottom+1):
   xs=np.flatnonzero(mask[y]); 
   if len(xs)<5:continue
   L,U=float(xs[0]),float(xs[-1]);width=U-L;mid=(U+L)*.5;pad=max(10,.7*width)
   # Find exterior edge transitions in the training silhouette. A joined
   # foreground building has no nearby exterior edge and is not a control.
   row=alpha[y];left=np.where(~row[:-1]&row[1:])[0]+1;right=np.where(row[:-1]&~row[1:])[0]
   # Track the actual alpha run from the annotated roof, not the
   # incorrectly calibrated geometric center (night can be shifted ~1 width).
   target=float(rr[lab]['actualRoofMark'][0]) if lastCenter is None else lastCenter
   runs=[]
   for l in left:
    if abs(l-target)>max(36,1.65*width):continue
    for u in right:
     span=u-l
     if not max(3,.13*width)<span<1.8*width:continue
     ctr=(l+u)/2
     if abs(ctr-target)>max(10,.75*width):continue
     density=row[l:u+1].mean()
     if density<(.82 if lab=='tower' else .43):continue
     if lastWidth is not None and (span>lastWidth*1.7+4 or span<lastWidth*.44-2):continue
     score=abs(ctr-target)+(.12*abs(span-width) if lastWidth is None else .5*abs(span-lastWidth))
     runs.append((score,l,u))
   if not runs:continue
   _,l,u=min(runs)
   lastCenter=(l+u)/2;lastWidth=u-l
   # Require actual alpha fill, except WFC's true hole.
   frac=row[l:u+1].mean()
   if frac<(.79 if lab=='tower' else .43):continue
   rawfit.append([y,(l+u)/2-mid,(u-l)/width,width,frac])
  data=np.array(rawfit)
  if len(data)<12:
   out[name][lab]={'controls':[], 'shiftPixels':shift.tolist(),'maximumSourceY':rr[lab]['maximumSourceY']}
   report.append({'source':name,'landmark':lab,'acceptedRows':len(data),'selected':False});continue
  # Robust smooth row-dependent offsets. Keep conservative bounds, reject
  # isolated observations and avoid unseen extrapolation beyond last row.
  xx=data[:,0];dx=median_filter(data[:,1],size=9);sc=median_filter(data[:,2],size=9)
  good=(abs(data[:,1]-dx)<np.maximum(3,data[:,3]*.14))&(abs(data[:,2]-sc)<.14)
  xx=xx[good];dx=gaussian_filter1d(dx[good],4);sc=gaussian_filter1d(sc[good],4)
  controls=[]
  for y,d,f in zip(xx[::5],dx[::5],sc[::5]):
   x=np.flatnonzero(mask[int(y)])
   controls.append([float(y),float((x[0]+x[-1])/2),float(d),float(f)])
  out[name][lab]={'controls':controls,'shiftPixels':shift.tolist(),'maximumSourceY':rr[lab]['maximumSourceY']}
  report.append({'source':name,'landmark':lab,'acceptedRows':len(xx),'selected':len(controls)>2,'rowRange':[float(xx.min()),float(xx.max())] if len(xx) else [],'medianShiftX':float(np.median(dx)) if len(xx) else None,'medianWidthScale':float(np.median(sc)) if len(xx) else None})
(O/'east-two-tower-mode-silhouette-warp-private.json').write_text(json.dumps(out,indent=2));(O/'east-two-tower-mode-silhouette-warp-public.json').write_text(json.dumps({'limits':'Source-only alpha-edge correspondence, bounded smooth row-dependent UV lookup. Not independent reserve fit. Controls require both exterior silhouette edges and coherent alpha occupancy. Fixed physical CP959 geometry unchanged.','rows':report},indent=2))
print(json.dumps(report,indent=2))
