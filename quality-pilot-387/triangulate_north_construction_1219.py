"""Triangulate stable upper structure corners of the visible late-2026
construction tower from street source geometry. No crane positions used as
permanent roof. First three provider-pose images fit, fourth is independent
partial reserve. Identify nearest mapped mass and avoid invented building."""
from pathlib import Path
import numpy as np,cv2,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-mapillary-1214';D=json.load(open(d/'manifest-1216-private.json'))[:4];C={q['id']:q['metadata'] for q in json.load(open(d/'camera-calibration-1216-private.json'))}
def camera(q):
 c=C[q['id']];lon,lat=c['computed_geometry']['coordinates'];O=np.array([(lon-121.48613468)*95183.2,c.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);R=cv2.Rodrigues(np.array(c['computed_rotation'],'f8'))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);f,k1,k2=c['camera_parameters'];return O,R,1024*f,k1,k2
cams=[camera(q) for q in D]
def proj(P,c):
 O,R,f,k1,k2=c;v=R@(P-O);u=v[:2]/max(v[2],.1);r2=np.dot(u,u);return u*(1+k1*r2+k2*r2*r2)*f+[512,384]
# manually identifiable top shoulder corners of the temporary concrete/steel
# core and large white weather-protection band, not cranes.
obs={'top-left':[[576,176],[627,174],[498,134],[625,203]],'top-right':[[607,175],[660,173],[533,133],None],'band-top-left':[[574,238],[625,230],[496,213],None],'band-top-right':[[609,237],[659,229],[534,211],None]}
G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));rows=[]
def fit(name,px):
 P=np.array([600,150,-1430.]);fun=lambda x:np.concatenate([proj(x,cams[i])-px[i] for i in range(3)]);sol=least_squares(fun,P,bounds=([150,10,-2200],[1300,500,-800]),loss='soft_l1',f_scale=2,max_nfev=2000);X=sol.x;pred=[proj(X,c) for c in cams];err=[float(np.linalg.norm(pred[i]-px[i])) if px[i] is not None else None for i in range(4)];return {'name':name,'pointWorldM':X.tolist(),'trainMedianPx':float(np.median(err[:3])),'reservePx':err[3],'projected':np.asarray(pred).tolist(),'observation':px,'errorsPx':err}
for n,a in obs.items():rows.append(fit(n,a))
top=np.mean([r['pointWorldM'] for r in rows[:2]],axis=0);bottom=np.mean([r['pointWorldM'] for r in rows[2:]],axis=0);mid=top[[0,2]];near=[]
for i,q in enumerate(G):
 v=np.asarray(q['V']);poly=cv2.convexHull(v[:,[0,2]].astype('f4')).reshape(-1,2);dist=cv2.pointPolygonTest(poly,tuple(map(float,mid)),True);near.append((dist,i,q['object'],float(v[:,1].max())))
near=sorted(near,reverse=True)[:10]
rep={'source':'Mapillary 2026 sequence source, CC BY-SA 4.0, provider camera ENU/focal and manual controls. No crane geometry used.','points':rows,'topCenterWorldM':top.tolist(),'bandCenterWorldM':bottom.tolist(),'nearestSceneFootprints':[{'signedDistanceM':x,'id':i,'object':n,'priorTopM':h} for x,i,n,h in near],'limits':'Longitudinal driving baseline, triangulation uncertainty and moving construction stages; not independent survey. Do not add geometry unless independently confirmed in walk.'};(d/'construction-1219-public.json').write_text(json.dumps({k:v for k,v in rep.items() if k!='points'}|{'trackErrors':[{'name':r['name'],'trainMedianPx':r['trainMedianPx'],'reservePx':r['reservePx']} for r in rows]},indent=2));(d/'construction-1219-private.json').write_text(json.dumps(rep,indent=2));print(rep)
