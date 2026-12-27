"""Actual wall behind independently matched source panels. Source-projected
front plane via panel corners, constrained top slope and lower inset opening.
Underlying wall absent in selected scene; unobserved thickness/interior
explicitly inferred rather than represented as surveyed geometry."""
import json,numpy as np,cv2
from scipy.optimize import least_squares
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(O/'stairwell-actual-display-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];F=K[0,0];cc=K[:2,2]
p=np.array(D['logo']['center']);a=(D['logo']['angle']+D['display']['angle'])/2;U=np.array([np.cos(a),0,np.sin(a)]);N=np.cross([0,1,0],U);N*=np.sign((C[65]-p)@N);offset=np.mean([np.dot(np.array(v['center']),N)for v in D.values()])-.075;p+=N*(offset-p@N)
def point(u,y):
 v=p+U*u;v[1]=y;return v
def proj(P,i):
 z=(P-C[i])@A.T;return z[:,:2]/z[:,2,None]*F+cc
def intersect(i,uv):
 ray=np.c_[(np.array(uv)-cc)/F,np.ones(len(uv))]@A;t=(offset-C[i]@N)/(ray@N);P=C[i]+ray*t[:,None];return np.c_[(P-p)@U,P[:,1]]
# Front wall actual top corner observations from training 62,65,67,
# separate native close row68 validation. Real wall top has shallow slope.
marks={62:[[716,575],[870,555]],65:[[585,631],[856,576]],67:[[790,823],[1210,669]],68:[[1025,1006],[1465,754]]}
prior=np.median(np.array([intersect(i,marks[i]) for i in [62,65,67]]),axis=0).ravel()
def geom(v):return np.array([point(v[0],v[1]),point(v[2],v[3])])
r=least_squares(lambda x:np.concatenate([(proj(geom(x),i)-marks[i]).ravel()for i in [62,65,67]]),prior,bounds=(prior-[1.,.5,.9,.5],prior+[1.,.5,.9,.5]),loss='soft_l1',f_scale=3,max_nfev=180);v=r.x
# Actual visible dark inset upper opening/jambs beneath the illuminated header.
# Upper left/right from separate source65 and 67; lower portion partially
# obscured by visitors, so use source65 bottom as inference.
opening={65:[[744,749],[833,737]],67:[[1069,1021],[1190,981]]}
op0=np.median(np.array([intersect(i,m)for i,m in opening.items()]),axis=0).ravel()
def opgeom(q):return np.array([point(q[0],q[2]),point(q[1],q[2])])
op=least_squares(lambda q:np.concatenate([(proj(opgeom(q),i)-m).ravel()for i,m in opening.items()]),[op0[0],op0[2],(op0[1]+op0[3])/2],bounds=([v[0]+.15,-.2,-4.5],[.4,v[2]-.12,-2.5]),loss='soft_l1',f_scale=3,max_nfev=100).x
bottom=float(intersect(65,[[856,859]])[0,1]);openBottom=float(intersect(65,[[793,856]])[0,1]);openBottom=min(openBottom,op[2]-.75)
bottom=min(bottom,openBottom-.05)
out={'planeOrigin':p.tolist(),'horizontalAxis':U.tolist(),'frontNormal':N.tolist(),'wallPlaneOffset':float(offset),'leftU':float(v[0]),'leftTop':float(v[1]),'rightU':float(v[2]),'rightTop':float(v[3]),'groundCandidate':bottom,'openingLeftU':float(op[0]),'openingRightU':float(op[1]),'openingTop':float(op[2]),'openingBottomCandidate':openBottom,'thicknessInferredM':.32,'frontWallTopWorld':geom(v).tolist()}
errs={i:np.linalg.norm(proj(geom(v),i)-marks[i],axis=1).tolist()for i in marks};operrs={i:np.linalg.norm(proj(opgeom(op),i)-m,axis=1).tolist()for i,m in opening.items()}
rep={'limits':'Actual front support plane from validated real plaque/display; top endpoints triangulated with three source views, fourth close source validation; actual inset opening top partly observed, lower extent and rear thickness inferred; whole source64/66/70 reserved. No existing wall ray support found before this fit.','widthM':float(v[2]-v[0]),'topSlopeM':float(v[3]-v[1]),'sourceTopCornerErrorsPx':errs,'openingWidthM':float(op[1]-op[0]),'sourceOpeningTopErrorsPx':operrs,'groundCandidateM':bottom,'openingBottomCandidateM':openBottom}
(O/'stairwell-actual-display-wall-geometry-private.json').write_text(json.dumps(out,indent=2));(O/'stairwell-actual-display-wall-geometry-public.json').write_text(json.dumps(rep,indent=2));print(out,rep)
# Actual source whole photo reserve overlays show where physical wall top and
# panel would land. No source64/66 pixels used in fitting.
for i in [64,66]:
 im=cv2.imread(str(O/f'local-canopy-source{i}-private.jpg'));pts=proj(geom(v),i);wall=proj(np.array([point(v[0],v[1]),point(v[2],v[3]),point(v[2],bottom),point(v[0],bottom)]),i)
 cv2.polylines(im,[np.int32(wall)],True,(0,220,255),2)
 for key,a0 in D.items():cv2.polylines(im,[np.int32(proj(np.array(a0['worldCorners']),i))],True,(40,230,40),2)
 x,y=np.maximum(np.floor(wall.min(0)-35).astype(int),0);X,Y=np.minimum(np.ceil(wall.max(0)+35).astype(int),[im.shape[1],im.shape[0]])
 cv2.imwrite(str(O/f'stairwell-display-wall-reserve{i}-overlay-private.jpg'),im[y:Y,x:X])
