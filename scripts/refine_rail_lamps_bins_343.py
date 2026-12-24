"""Fit visible lamp shade centers against the already measured mounts and
rectify public photographic bin face. Two/three training views only."""
import json,cv2,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
root=Path('near-rail-pier2-334');V=json.load(open(root/'views.json'));out=Path('rail-refine-343');out.mkdir(exist_ok=True)
report=json.load(open('rail-piers-337/report.json'));piers=report['piers']
def project(P,i):
 q=V[i];x,y,z=np.array(q['rotationWorldToCamera'])@(np.array(P)-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsics'];return np.array([x/z*fx+cx,y/z*fy+cy])
def ray(o):
 i,u,v=o;q=V[i];fx,fy,cx,cy=q['intrinsics'];R=np.array(q['rotationWorldToCamera']);d=R.T@np.array([(u-cx)/fx,(v-cy)/fy,1]);return np.array(q['cameraWorldM']),d/np.linalg.norm(d)
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for o in obs:
  C,d=ray(o);I=np.eye(3)-np.outer(d,d);A+=I;b+=I@C
 return np.linalg.solve(A,b)
shade={
 'A':[(0,1079,76),(1,689,67),(2,297,62)],
 'B':[(3,1117,52),(4,822,65),(5,357,55)]}
for p in piers:
 obs=shade[p['id']];old=np.array(next(q['centerWorldM'] for q in json.load(open('bund-progress/data/reconstruction/mapillary-490-south-lamps.json'))['fixtures'] if abs(q['centerWorldM'][2]-p['shadeAnchorZ'])<.1));mount=np.array(p['mountWorldM']);raw=tri(obs)
 # Preserve a physically near-vertical pole, fit actual luminous center.
 def res(q):
  P=np.array([mount[0]+q[0],q[1],mount[2]+q[2]])
  return np.r_[np.concatenate([project(P,o[0])-o[1:] for o in obs]),q[[0,2]]*28]
 opt=least_squares(res,[0,raw[1],0],bounds=([-.13,1.4,-.13],[.13,3.4,.13]),loss='soft_l1',f_scale=7)
 P=np.array([mount[0]+opt.x[0],opt.x[1],mount[2]+opt.x[2]])
 err=lambda x:[float(np.linalg.norm(project(x,o[0])-o[1:])) for o in obs]
 p['shadeWorldM']=P.tolist();p['shadeFit']={'oldErrorsPixels':err(old),'correctedErrorsPixels':err(P),'unconstrainedErrorsPixels':err(raw),'verticalOffsetXZ':opt.x[[0,2]].tolist()}
 print(p['id'],'old',old,err(old),'raw',raw,err(raw),'new',P,err(P))
# Bin front face is visible in two training photos; actual storage container
# is mounted in front of pier A. Approximate lid thickness/depth from observed
# face pose and front-to-pier separation.
labels={
 'TL':[(1,665,423),(2,345,513)],
 'TR':[(1,747,413),(2,466,490)],
 'BL':[(1,665,496),(2,362,597)],
 'BR':[(1,744,485),(2,478,579)]}
B={k:tri(oo) for k,oo in labels.items()}
top=(B['TL']+B['TR'])/2;bot=(B['BL']+B['BR'])/2;D=B['TR']-B['TL'];tan=np.arctan2(D[0],D[2]);wd=np.linalg.norm(D[[0,2]]);h=top[1]-bot[1];center=(top+bot)/2;depth=.33
print('bin corners',B,'width/height',wd,h,'center',center)
# Exact front face photograph only; text/markings from actual capture.
W,H=448,352;dest=np.array([[0,0],[W-1,0],[0,H-1],[W-1,H-1]],'f4');faces=[]
for i in [1,2]:
 pts=np.array([next([o[1],o[2]] for o in labels[k] if o[0]==i) for k in ['TL','TR','BL','BR']],'f4');m=cv2.getPerspectiveTransform(pts,dest);img=cv2.imread(str(root/f'rail-{i}.jpg'));faces.append(cv2.warpPerspective(img,m,(W,H),flags=cv2.INTER_CUBIC))
# Favor sharper/closer second source, blend actual first to reduce blur.
tex=np.uint8(.25*faces[0]+.75*faces[1]);cv2.imwrite(str(out/'rail-bin-front-343.webp'),tex,[cv2.IMWRITE_WEBP_QUALITY,96])
bin={'id':'A-bin','frontCenterXZ':center[[0,2]].tolist(),'baseY':float(bot[1]),'angleRad':float(tan),'widthM':float(wd),'frontHeightM':float(h),'depthM':depth,'lidRiseM':.14,'frontFile':'rail-bin-front-343.webp','trainingViews':2,'cornerReprojectionPixels':{k:[float(np.linalg.norm(project(B[k],o[0])-o[1:])) for o in oo] for k,oo in labels.items()},'limit':'Two training views triangulate visible front corners; rear/lid depth approximate, photo rectified from training sources.'}
r={'piers':piers,'bin':bin,'limits':'Luminous centers fitted nearly vertically above measured mounts, not surveyed. Bin visible in two distinct training views; depth/lid approximate.'};(out/'report.json').write_text(json.dumps(r,indent=2))
