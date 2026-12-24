"""Reconstruct rail top path from manually traced visible static top rail
segments in seven calibrated Mapillary TRAIN panoramas. Fit one common
height relative to the existing pavement (not surveyed), optimize
multi-view agreement and compare to prior rail geometry. No holdouts used."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw
out=Path('rail-curve-335');out.mkdir(exist_ok=True)
root=Path('near-rail-pier2-334');V=json.load(open(root/'views.json'));route=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'))
# Each list is separate at occluded intervals. Coordinates are manually
# observed center of handrail top (visible pixel), not inferred person edges.
traces={
0:[[(319,394),(445,382),(473,367)],[(523,339),(561,323),(615,309),(701,300),(770,301),(850,305),(918,311),(974,296)]],
1:[[(0,431),(73,414),(150,402),(198,397)],[(293,394),(370,395),(452,407),(508,422),(602,401)],[(747,383),(837,365),(907,351)],[(985,342),(1060,326),(1160,309),(1210,298)]],
2:[[(0,473),(64,487),(117,503),(210,495),(298,483)],[(490,455),(570,438),(697,417)],[(790,399),(890,379),(990,360),(1080,344)]],
3:[[(18,583),(100,570),(244,543),(321,526)],[(490,497),(580,474),(720,445),(822,423),(930,402)]],
4:[[(100,545),(210,527),(310,508),(450,481),(577,455),(693,432)],[(848,405),(923,389),(948,349)],[(1030,311),(1108,303),(1248,311)]],
5:[[(0,589),(150,557),(331,523)],[(534,483),(646,463),(700,407),(750,371)],[(820,349),(900,337),(951,335)],[(1050,341),(1160,351),(1220,339)]],
6:[[(0,512),(40,500)],[(160,469),(263,444),(344,431),(438,421)],[(511,421),(609,432),(717,460),(826,432)],[(972,402),(1000,393)],[(1100,368),(1240,342)]]
}
a,b,c=route['ground']['planeBands'][-1]['planeYXZ']
zgrid=np.arange(185,225.001,.15)
def ray_points(i,xy,h):
 q=V[i];fx,fy,cx,cy=q['intrinsics'];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);xy=np.asarray(xy);d=np.column_stack([(xy[:,0]-cx)/fx,(xy[:,1]-cy)/fy,np.ones(len(xy))])@R
 # y = a*x + b*z + c + h
 t=(a*C[0]+b*C[2]+c+h-C[1])/(d[:,1]-a*d[:,0]-b*d[:,2])
 X=C+t[:,None]*d;return X[(t>0)&(t<30)]
def samples(h):
 rows=[]
 for i,segs in traces.items():
  row=np.full(len(zgrid),np.nan)
  for seg in segs:
   xy=[]
   for u,v in zip(seg,seg[1:]):
    n=max(2,int(np.linalg.norm(np.array(v)-u)/4));xy.extend(np.linspace(u,v,n))
   P=ray_points(i,xy,h)
   if len(P)<2:continue
   idx=np.argsort(P[:,2]);P=P[idx];ok=(zgrid>=P[0,2])&(zgrid<=P[-1,2])
   row[ok]=np.interp(zgrid[ok],P[:,2],P[:,0])
  rows.append(row)
 return np.asarray(rows)
def cost(h):
 X=samples(h);cnt=np.isfinite(X).sum(0);ok=cnt>=2;M=np.nanmedian(X[:,ok],axis=0)
 dis=np.abs(X[:,ok]-M);return np.nanmedian(dis)+.25*np.nanmean(np.clip(dis,0,1))+.005/np.mean(ok)
r=minimize_scalar(cost,bounds=(.75,1.30),method='bounded',options={'xatol':.002});h=float(r.x);X=samples(h);cnt=np.isfinite(X).sum(0)
# Protect against isolated incorrect curves. Require 2+ independent views.
M=np.full(len(zgrid),np.nan);spread=M.copy();good=cnt>=2;M[good]=np.nanmedian(X[:,good],axis=0);spread[good]=np.nanmedian(abs(X[:,good]-M[good]),axis=0)
ok=good&(spread<.30)
# only span actually covered; interpolated gaps explicitly flagged
inds=np.where(ok)[0];i0,i1=inds[0],inds[-1];z=zgrid[i0:i1+1];x=np.interp(z,zgrid[ok],M[ok]);x=gaussian_filter1d(x,1.1)
# Existing route + interpolation implementation
anchors=sorted([q['pose']['cameraLocalM'] for q in route['views']],key=lambda q:q[2]);anc=np.array(anchors);nodes=route['railExtension']['nodes'];old=np.interp(z,anc[:,2],anc[:,0])+np.maximum(3.5,np.interp(z,[r['zM'] for r in nodes],[r['offsetM'] for r in nodes]))
ground=lambda x,z:a*x+b*z+c
pred=np.column_stack([x,ground(x,z)+h,z]);res=[]
for i,row in enumerate(X):
 test=np.isfinite(row)&ok
 if test.any():res.append({'viewOrdinal':i,'samples':int(test.sum()),'medianDisagreementM':float(np.median(abs(row[test]-M[test])))})
# Leave a whole training trace out; compare to fitted remaining paths
loo=[]
for i in range(len(X)):
 others=np.delete(X,i,axis=0);valid=(np.isfinite(others).sum(0)>=2)&np.isfinite(X[i])
 if valid.any():loo.append({'viewOrdinal':i,'samples':int(valid.sum()),'medianDisagreementM':float(np.median(abs(X[i,valid]-np.nanmedian(others[:,valid],axis=0))))})
report={'heightM':h,'heightCost':float(r.fun),'worldRangeM':[float(z[0]),float(z[-1])],'lengthM':float(z[-1]-z[0]),'supportedGridCells':int(ok.sum()),'interpolatedGridCells':int(len(z)-ok.sum()),'medianViewDisagreementM':float(np.nanmedian(spread[ok])),'maxDifferencePriorM':float(np.max(abs(x-old))),'medianDifferencePriorM':float(np.median(abs(x-old))),'viewDiagnostics':res,'leaveOneTrainingViewOut':loo,'limits':'Top rail manually traced, inferred shared height relative to existing ground. Curves supported by multi-view ray/plane intersections, missing short pieces interpolated. Whole-photo held-out fixture comparisons required.'}
print(json.dumps(report,indent=2));(out/'report.json').write_text(json.dumps(report,indent=2));(out/'curve.json').write_text(json.dumps({'heightM':h,'points':[{'x':float(p[0]),'y':float(p[1]),'z':float(p[2]),'support':int(n),'observed':bool(q)} for p,n,q in zip(pred,cnt[i0:i1+1],ok[i0:i1+1])]},indent=2))
# Actual training traces and reconstructed curve overlay.
canvas=Image.new('RGB',(1500,3*319),'#222');colors=['#ffe600','#55faff']
for i in range(7):
 im=Image.open(root/f'rail-{i}.jpg');d=ImageDraw.Draw(im)
 for seg in traces[i]:d.line(seg,fill=colors[0],width=3)
 q=V[i];R=np.array(q['rotationWorldToCamera']);C=np.array(q['cameraWorldM']);fx,fy,cx,cy=q['intrinsics'];P=(pred-C)@R.T;uv=np.column_stack([P[:,0]/P[:,2]*fx+cx,P[:,1]/P[:,2]*fy+cy])
 for j in range(len(uv)-1):
  if P[j,2]>0 and np.all((uv[j]>0)&(uv[j]<[1250,760])) and np.all((uv[j+1]>0)&(uv[j+1]<[1250,760])):d.line((tuple(uv[j]),tuple(uv[j+1])),fill=colors[1],width=2)
 im.thumbnail((500,304));canvas.paste(im,((i%3)*500,(i//3)*319));ImageDraw.Draw(canvas).text(((i%3)*500+5,(i//3)*319+304),f'Train {i}: traced yellow, fitted cyan',fill='white')
canvas.save(out/'training-curve-overlay.jpg',quality=91)
