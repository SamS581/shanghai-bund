"""Fit approximate common principal column shaft radius from actual native
photographed apparent widths at visible midshaft rows. Uses measured
upright axes (647), original camera calibration and only training images."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387/hsbc-front-646');D={int(q['key'].replace('view-','')):q for q in json.load(open(p/'manifest.json'))['sources']};F=json.load(open(p/'portico-fit-647-private.json'));A=np.array(F['columnTopWorldM']);B=np.array(F['columnBottomWorldM']);C=(A+B)/2;th=np.linspace(0,2*np.pi,180,endpoint=False)
# Manually picked visible shaft widths, excluding 160 left base occlusions.
# Only visible edge width; photos include shadows/capital shape uncertainty.
O={135:[[615,635],[672,695],[724,748],[786,807]],160:[[625,646],[688,710],[756,777],[815,836]],190:[[636,657],[707,727],[766,787],[822,842]],220:[[666,683],[713,732],[761,778],[804,819]]}
def width(r,z,k):
 q=D[z];P=C[k]+np.stack([r*np.cos(th),np.zeros(len(th)),r*np.sin(th)],axis=-1);v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];u=v[:,0]/v[:,2]*W*fx+W*cx;return float(u.max()-u.min())
rows=[(z,k,v[1]-v[0]) for z,oo in O.items() for k,v in enumerate(oo)]
def err(a,rows):return np.array([width(a[0],z,k)-w for z,k,w in rows])
r=least_squares(lambda a:err(a,rows),[.8],bounds=([.35],[1.55]),loss='soft_l1',f_scale=2).x;e=np.abs(err(r,rows));L=[]
for z in O:
 x=least_squares(lambda a:err(a,[a0 for a0 in rows if a0[0]!=z]),r,bounds=([.35],[1.55]),loss='soft_l1',f_scale=2).x;L.extend(np.abs(err(x,[a0 for a0 in rows if a0[0]==z])))
rep={'commonRadiusM':float(r[0]),'commonDiameterM':float(r[0]*2),'medianWidthFitPx':float(np.median(e)),'medianLeaveOneCameraOutPx':float(np.median(L)),'observations':O,'limits':'Approximate manually measured shaft widths; shared cylindrical shaft, original diameter may taper. Bases/capitals and fluting modeled from actual appearance independently.'};(p/'column-radius-fit-648-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items() if k!='observations'},indent=2))
