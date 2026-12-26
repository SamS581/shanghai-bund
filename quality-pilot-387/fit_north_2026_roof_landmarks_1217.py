"""2026 street capture gives an independent lateral view of north context
object 25 (OSM 1323407615). Fit roof corners with known provider pose and
camera focal/radial parameters. Approximate manual points and shared georef;
three source photos fit, fourth excluded and evaluated. No texture transfer."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'north-context-mapillary-1214';D=json.load(open(d/'manifest-1216-private.json'))[:4];C={q['id']:q['metadata'] for q in json.load(open(d/'camera-calibration-1216-private.json'))};G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'))[25]
V=np.unique(np.round(np.asarray(G['V']),3),axis=0);base=V[V[:,1]<0];top=V[V[:,1]>0]
# Source corners leftmost main roof front edge, front/right visible wall junction,
# and far edge of visible right side. Manual positions at 1024 x 768.
obs=np.array([[[465,203],[519,200],[537,214]],[[523,217],[568,216],[589,231]],[[364,139],[426,138],[456,159]],[[523,257],[558,252],[578,269]]],float)
# Project nearest three mapped footprint corners (left A, near right D, far right C)
xz=np.array([[530.87,-1393.27],[548.49,-1358.80],[607.75,-1388.86]]);cent=xz.mean(0)
def camera(q):
 c=C[q['id']];lon,lat=c['computed_geometry']['coordinates'];O=np.array([(lon-121.48613468)*95183.2,c.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);R=cv2.Rodrigues(np.array(c['computed_rotation'],'f8'))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);f,k1,k2=c['camera_parameters'];return O,R,1024*f,k1,k2
cams=[camera(q) for q in D]
def make(a):
 h,dx,dz,scale=a;u=(xz-cent)*scale+cent+[dx,dz];return np.stack([u[:,0],np.full(3,h),u[:,1]],1)
def project(P,q):
 O,R,f,k1,k2=q;r=(P-O)@R.T;u=r[:,:2]/r[:,2,None];r2=(u*u).sum(1);u*=1+(k1*r2+k2*r2*r2)[:,None];return u*f+[512,384]
def pred(a):return np.array([project(make(a),q) for q in cams])
def fun(a):return np.r_[(pred(a)[:3]-obs[:3]).ravel(),a[1]/8,a[2]/8,(a[3]-1)*10]
init=[163.6,0,0,1];fit=least_squares(fun,[90,0,0,1],bounds=([25,-32,-32,.72],[200,32,32,1.28]),loss='soft_l1',f_scale=3,max_nfev=5000);a=fit.x;before=np.linalg.norm(pred(init)-obs,axis=2);after=np.linalg.norm(pred(a)-obs,axis=2);uv=pred(a);U0=pred(init)
res={'object':G['object'],'source':'Mapillary CC BY-SA 4.0 2026 capture, provider angle-axis georeferenced pose; OSM ODbL 1.0 footprint; manual roof corners estimated at 1024 resolution.','trainingCameraCount':3,'independentWholeImageCount':1,'fitRoofYAboveLocalDatumM':float(a[0]),'fitFootprintOffsetXZ_M':a[1:3].tolist(),'fitFootprintScale':float(a[3]),'baselineRoofYAboveDatumM':163.6,'trainingMedianErrorPx':float(np.median(after[:3])),'independentMedianErrorPx':float(np.median(after[3])),'priorIndependentMedianErrorPx':float(np.median(before[3])),'sourceOrderErrorsBeforeAfterPx':[[before[k].tolist(),after[k].tolist()] for k in range(4)],'limitations':'Single driving sequence and provider poses not fully independent survey. Manual correspondence approximate, heldout photo position separated by 55m or more. Model footprint uncertainty and 2020 height-source bias retained; requires actual promenade views for integration.'}
(d/'roof-1217-public.json').write_text(json.dumps(res,indent=2));(d/'roof-1217-private.json').write_text(json.dumps({'fit':a.tolist(),'sourceImages':[q['id'] for q in D],'observations':obs.tolist(),'worldCorners':make(a).tolist()},indent=2));print(res,flush=True)
# overlay actual training and frozen street-side reserve
im=Image.new('RGB',(1024*2,430*2),'#222');dr=ImageDraw.Draw(im)
for k,q in enumerate(D):
 pic=Image.open(d/q['image']).convert('RGB').crop((0,0,1024,410));g=ImageDraw.Draw(pic)
 for col,pts in [('orange',U0[k]),('lime',uv[k])]:
  g.line(list(map(tuple,pts)),fill=col,width=3)
  for u in pts:g.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline=col,width=2)
 for u in obs[k]:g.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=2)
 x=k%2*1024;y=k//2*430;im.paste(pic,(x,y));dr.text((x+4,y+412),('WITHHELD ' if k==3 else 'Training ')+q['id']+f" | error {np.median(before[k]):.1f} → {np.median(after[k]):.1f} px",fill='white')
im.save(d/'roof-1217-proof-private.jpg',quality=94)
