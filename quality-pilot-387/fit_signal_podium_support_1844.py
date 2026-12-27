"""Constrain connected lower podium from visible manual cornice corner correspondences and existing shaft shape.
Three exact measured east-cornice support points, inferred rear completion and north inset.
No reserved color or landmarks used in fitting.
"""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-guangming-podium-fit-1844';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']};K=np.array(json.load(open(A/'podium-current-overlay-public.json'))['capXZ'])
def camera(q):
 C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['W'],q['H'],q['F']
def ray(row,xy):
 C,f,r,u,W,H,F=camera(cams[row]);v=f+(xy[0]-(W-1)/2)*r/F-(xy[1]-(H-1)/2)*u/F;return C,v/np.linalg.norm(v)
def project(row,P):
 C,f,r,u,W,H,F=camera(cams[row]);v=np.array(P)-C;z=v@f;return np.array([(W-1)/2+F*(v@r)/z,(H-1)/2-F*(v@u)/z])
def fit(m):
 cs,ds=map(np.asarray,zip(*(ray(i,p)for i,p in m.items())));T=np.eye(3)[None,:,:]-ds[:,:,None]*ds[:,None,:];P=np.linalg.lstsq(T.sum(0),(T@cs[:,:,None]).sum(0).ravel(),rcond=None)[0]
 P=least_squares(lambda x:np.concatenate([project(i,x)-p for i,p in m.items()]),P,loss='soft_l1',f_scale=2).x
 return P, {str(i):float(np.linalg.norm(project(i,P)-p))for i,p in m.items()}
marks={
'eastNearCorniceTop':{59:(452,344),63:(443,326),67:(455,304),73:(494,298)},
'eastNearCorniceUnder':{59:(455,359),63:(448,343),67:(458,320),73:(497,314)},
'eastFarCorniceTop':{73:(390,365),77:(374,361),81:(366,351)},
'eastFarCorniceUnder':{73:(394,382),77:(376,375),81:(368,365)}
}
points={};errors={}
for k,m in marks.items():points[k],errors[k]=fit(m)
D=np.roll(K,-1,axis=0)-K;L=np.linalg.norm(D,axis=1);E=D/L[:,None];N=E[:,[1,0]]*[1,-1];C=(N*K).sum(1)
under=np.array([points['eastNearCorniceUnder'],points['eastFarCorniceUnder']]);eastInset=float(np.mean((under[:,[0,2]]-K[3])@N[3]));topY=float(np.mean(under[:,1]));# measured east under-cornice approximate
# bounded support hypothesis: east measured plane, north and chamfer inset estimates; unknown rear mass retained.
offset=np.array([-.50,-.48,-.18,eastInset,-.50,-.50])
wall=[]
for i in range(6):
 k=(i-1)%6;wall.append(np.linalg.solve(np.stack([N[k],N[i]]),[C[k]+offset[k],C[i]+offset[i]]))
wall=np.array(wall)
def intersect(row,p):
 C0,v=ray(row,p);hits=[]
 for i in range(len(wall)):
  a,b=wall[i],wall[(i+1)%len(wall)];e=b-a;L=np.linalg.norm(e);e/=L;n=np.array([e[1],-e[0]])
  den=n@v[[0,2]]
  if den>=-1e-8:continue
  t=n@(a-C0[[0,2]])/den
  P=C0+v*t;u=e@(P[[0,2]]-a)
  if t>0 and -.4<u<L+.4 and -7<P[1]<26:hits.append((t,i,u,P[1],P.tolist()))
 return min(hits)if hits else None
# Approximate visible window/pilaster boundaries in source training photos. Row59/63 near chamfer; row73/77/81 east bays.
features={
59:[('glassUpperLeft',465,378),('glassUpperRight',523,380),('glassLowerLeft',465,470),('glassLowerRight',521,473),('nextGlassUpperLeft',545,386),('nextGlassUpperRight',583,390),('trimUpper',458,348),('trimLower',462,365),('lowerArchedWindowTop',487,527)],
63:[('glassUpperLeft',454,365),('glassUpperRight',527,370),('glassLowerLeft',457,473),('glassLowerRight',525,477),('nextGlassUpperLeft',550,374),('nextGlassUpperRight',590,380),('trimUpper',446,329),('trimLower',449,345),('lowerArchedWindowTop',492,539)],
67:[('glassUpperLeft',474,350),('trimUpper',456,304)],
73:[('glassUpperRight',596,385),('nextGlassUpperLeft',612,369),('nextGlassUpperRight',644,378),('nextGlassUpperLeft',657,389),('nextGlassUpperRight',675,397),('nextGlassUpperLeft',690,403),('nextGlassUpperRight',719,418)],
77:[('glassUpperLeft',390,400),('glassUpperRight',405,394),('nextGlassUpperLeft',431,385),('nextGlassUpperRight',470,373),('glassLowerLeft',390,485),('glassLowerRight',405,488),('nextGlassLowerLeft',431,482),('nextGlassLowerRight',469,478)],
81:[('glassUpperLeft',384,407),('glassUpperRight',403,398),('nextGlassUpperLeft',441,395),('nextGlassUpperRight',493,383),('glassLowerLeft',384,543),('glassLowerRight',403,542),('nextGlassLowerLeft',442,492),('nextGlassLowerRight',493,486)]
}
obs=[]
for row,ls in features.items():
 for name,x,y in ls:
  h=intersect(row,(x,y))
  if h:obs.append({'row':row,'feature':name,'pixel':[x,y],'wallEdge':h[1],'alongM':h[2],'Y':h[3]})
stats={}
for name in ['upper','lower','arch','trim']:
 if name=='upper':f=lambda q:'Upper' in q['feature']and 'Glass' in q['feature'].capitalize()
 elif name=='lower':f=lambda q:'Lower' in q['feature']and 'Glass' in q['feature'].capitalize()
 elif name=='arch':f=lambda q:q['feature']=='lowerArchedWindowTop'
 else:f=lambda q:'trim' in q['feature']
 v=[q['Y']for q in obs if f(q)];stats[name]=np.percentile(v,[10,50,90]).tolist()if v else None
report={'limits':'Four manually marked cornice correspondences across 3–4 training camera poses each, approximate and occluded. East underside plane and height fit; other front insets estimated from actual cap and source appearance. No survey claim. Existing mapped wider rear body remains unverified. Manual window marks project to proposed support planes, not independently measured depths.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in points.items()},'reprojectionPx':errors,'cornerTopYMedian':float(np.mean([points['eastNearCorniceTop'][1],points['eastFarCorniceTop'][1]])),'undersideY':topY,'eastMeasuredInwardM':eastInset,'edgeInsetsM':offset.tolist(),'shaftCapXZ':K.tolist(),'candidateSupportXZ':wall.tolist(),'projectedWindowObservations':obs,'heightRanges':stats}
(O/'podium-support-fit-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k]for k in ['pointsXYZ','reprojectionPx','undersideY','eastMeasuredInwardM','candidateSupportXZ','heightRanges']},indent=2))
