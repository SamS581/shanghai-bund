"""Fit physical front faces and mount locations for real lamp piers A/B.
All measurements from public training panoramas. Fitted back depth is
approximate where hidden; front texture from unoccluded B views."""
import json
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
root=Path('near-rail-pier2-334');V=json.load(open(root/'views.json'));out=Path('rail-piers-337');out.mkdir(exist_ok=True)
r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));a,b,c=r['ground']['planeBands'][-1]['planeYXZ']
# A front right bottom is occluded by the bins, so not labelled.
A={
 'TL':[(0,976,304),(1,620,416),(2,302,485)],
 'TR':[(0,1055,297),(1,748,385),(2,488,450)],
 'BL':[(0,969,369),(1,617,490),(2,329,586)],
 'mount':[(0,1005,291),(1,677,378),(2,390,451)],
 'backL':[(0,959,294),(1,605,391),(2,301,453)]}
B={
 'TL':[(3,947,402),(4,711,429),(5,333,523)],
 'TR':[(3,1072,378),(4,846,404),(5,533,482)],
 'BL':[(3,932,486),(4,707,521),(5,362,625)],
 'BR':[(3,1044,461),(4,829,494),(5,541,586)],
 'mount':[(3,1005,377),(4,772,401),(5,437,484)],
 'backL':[(3,930,383),(4,695,409),(5,341,490)]}
def ray(o):
 i,u,v=o;q=V[i];fx,fy,cx,cy=q['intrinsics'];R=np.array(q['rotationWorldToCamera']);d=R.T@np.array([(u-cx)/fx,(v-cy)/fy,1]);return np.array(q['cameraWorldM']),d/np.linalg.norm(d)
def fit(oo):
 A=np.zeros((3,3));b=np.zeros(3)
 for o in oo:
  C,d=ray(o);M=np.eye(3)-np.outer(d,d);A+=M;b+=M@C
 return np.linalg.solve(A,b)
def project(P,i):
 q=V[i];x,y,z=np.array(q['rotationWorldToCamera'])@(P-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsics'];return np.array([x/z*fx+cx,y/z*fy+cy])
def coords(q):
 x,z,theta,w,h,dep,mountDepth,mountAlong=q
 t=np.array([np.sin(theta),0,np.cos(theta)]);n=np.array([np.cos(theta),0,-np.sin(theta)]);p=np.array([x,a*x+b*z+c,z]);tl=p-t*w/2+np.array([0,h,0]);tr=p+t*w/2+np.array([0,h,0])
 return {'TL':tl,'TR':tr,'BL':tl-[0,h,0],'BR':tr-[0,h,0],'backL':tl+n*dep,'backR':tr+n*dep,'mount':p+np.array([0,h,0])+n*mountDepth+t*mountAlong}
def solve(obs):
 pts={k:fit(v) for k,v in obs.items()};center=(pts['TL']+pts['TR'])/2;d=pts['TR']-pts['TL'];th=np.arctan2(d[0],d[2]);w=np.linalg.norm(d[[0,2]]);x,z=center[[0,2]];h=center[1]-(a*x+b*z+c)
 def residual(q,subset=None):
  P=coords(q);res=[]
  for k,oo in obs.items():
   for o in oo:
    if subset is not None and o[0] not in subset:continue
    res.extend(project(P[k],o[0])-o[1:])
  # mild rectangular/nonnegative constraints only
  res.extend([(q[5]-.50)*2,(q[6]-q[5]/2)*8,q[7]*3])
  return np.array(res)
 lo=[x-1,z-1,th-.5,1.0,.65,.15,.02,-.4];hi=[x+1,z+1,th+.5,2.0,1.4,1.0,.95,.4]
 p0=[x,z,th,np.clip(w,1.01,1.99),np.clip(h,.66,1.39),.5,.25,0]
 sol=least_squares(residual,p0,bounds=(lo,hi),loss='soft_l1',f_scale=6,max_nfev=500)
 P=coords(sol.x);err={k:[float(np.linalg.norm(project(P[k],o[0])-o[1:])) for o in oo] for k,oo in obs.items()};ids=sorted(set(o[0] for oo in obs.values() for o in oo));loo={}
 for i in ids:
  ls=least_squares(lambda q:residual(q,set(ids)-{i}),sol.x,bounds=(lo,hi),loss='soft_l1',f_scale=6,max_nfev=300)
  PP=coords(ls.x);loo[str(i)]=[float(np.linalg.norm(project(PP[k],o[0])-o[1:])) for k,oo in obs.items() for o in oo if o[0]==i]
 q=sol.x;return {'frontCenterXZ':[float(q[0]),float(q[1])],'tangentAngleRad':float(q[2]),'widthM':float(q[3]),'heightM':float(q[4]),'depthM':float(q[5]),'mountWorldM':P['mount'].tolist(),'corners':{k:v.tolist() for k,v in P.items()},'fitReprojectionPixels':err,'medianFitPixels':float(np.median([v for e in err.values() for v in e])),'leaveOneViewOutPixels':loo}
pa,pb=solve(A),solve(B);print(json.dumps({'A':pa,'B':pb},indent=2))
# Perspective rectify the clean front stone panel B to its fitted aspect.
# The observed front corner annotations (rather than fitted image coords)
# prevent background bleeding. Exclude a narrow border; real seams retained.
tw,th=640,420;uv=np.array([[0,0],[tw-1,0],[0,th-1],[tw-1,th-1]],'f4');imgs=[]
for i in [3,4,5]:
 pts=np.array([next([o[1],o[2]] for o in B[k] if o[0]==i) for k in ['TL','TR','BL','BR']],'f4');ctr=pts.mean(0);pts=ctr+(pts-ctr)*.97
 M=cv2.getPerspectiveTransform(pts,uv);I=cv2.imread(str(root/f'rail-{i}.jpg'));w=cv2.warpPerspective(I,M,(tw,th),flags=cv2.INTER_CUBIC);imgs.append(w)
arr=np.stack(imgs);stone=np.uint8(np.median(arr,axis=0));cv2.imwrite(str(out/'rail-pier-front-337.webp'),stone,[cv2.IMWRITE_WEBP_QUALITY,96])
# Uniform curb side texture: unseamed 1/4-panel region from the same actual
# surface; no invented photo content.
crop=stone[37:175,355:575];cv2.imwrite(str(out/'rail-curb-stone-337.webp'),cv2.resize(crop,(256,160)),[cv2.IMWRITE_WEBP_QUALITY,95])
report={'piers':[dict(pa,id='A',shadeAnchorZ=196.87299),dict(pb,id='B',shadeAnchorZ=205.27453)],'texture':{'file':'rail-pier-front-337.webp','sourceViews':[3,4,5],'width':tw,'height':th,'source':'Mapillary andreymaznyak CC-BY-SA 4.0; actual perspective-rectified face, median fusion'},'limits':'Rectangular solid fitted to observed front and back corner and lamp mount training labels. Hidden side and rear estimated. A front bottom-right occluded, B unoccluded texture reused as compatible appearance; bin not modelled. Independent actual browser QA required.'}
(out/'report.json').write_text(json.dumps(report,indent=2))
# QA visual measured corners and fitted rectangle.
grid=Image.new('RGB',(1500,650),'#222')
for row,(obs,model) in enumerate([(A,pa),(B,pb)]):
 ids=sorted(set(o[0] for q in obs.values() for o in q));P={k:np.array(v) for k,v in model['corners'].items()}
 for j,i in enumerate(ids):
  im=Image.open(root/f'rail-{i}.jpg');d=ImageDraw.Draw(im);corn=['TL','TR','BR','BL','TL'];d.line([tuple(project(P[k],i)) for k in corn],fill='#00ffff',width=3);d.line([tuple(project(P[k],i)) for k in ['TL','backL','backR','TR']],fill='#66aaff',width=3)
  for k,oo in obs.items():
   for o in oo:
    if o[0]==i:
     u,v=o[1:];d.ellipse((u-4,v-4,u+4,v+4),outline='#ffff00',width=2)
  im.thumbnail((500,304));grid.paste(im,(j*500,row*325));ImageDraw.Draw(grid).text((j*500+5,row*325+304),f'Pier {"AB"[row]} train {i}, approximate fit',fill='white')
grid.save(out/'pier-fit-overlay.jpg',quality=94)
