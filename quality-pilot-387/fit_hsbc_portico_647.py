"""Measure the four real HSBC central portico column axes from native
training panoramas: joint 3D plane/orientation, equal spacing and actual
column top/bottom heights. Several lower observations are occluded and
excluded. No heldout photographs used; actual source overlay diagnostic."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/hsbc-front-646');D={int(q['key'].replace('view-','')):q for q in json.load(open(p/'manifest.json'))['sources']}
# Each of four column shaft axes from actual photographed capital underside
# to plinth top in source crop. Left->right is south->north along waterfront.
O={
135:{0:([623.5,723],[624,863.3]),1:([682.6,717.1],[682.6,861.2]),2:([734.4,711.4],[734.4,859.9]),3:([794.9,706.3],[794.9,858.5])},
160:{0:([633.6,719.3],None),1:([699.8,714.9],None),2:([764.6,713.5],[764.6,862.8]),3:([825.8,710.6],[825.8,863.5])},
190:{0:([646.6,717.1],[646.6,862.1]),1:([717.1,719.3],[717.1,865.7]),2:([776.2,721.4],[776.2,864.9]),3:([831.6,723],[831.6,867])},
220:{0:([674.6,717.8],[674.6,836.8]),1:([721.4,720.7],[721.4,839]),2:([768.2,724.3],[768.2,841.4]),3:([810.7,726.5],[810.7,842])}
}
rows=[(z,k,i,np.array(v)) for z,points in O.items() for k,pair in points.items() for i,v in enumerate(pair) if v is not None]
def xyz(a,k,band):
 x,z,angle,spacing,top,bot=a;th=np.deg2rad(angle);N=np.array([np.sin(th),0,-np.cos(th)]);return np.array([x,top if band==0 else bot,z])+N*(k-1.5)*spacing
def proj(X,q):
 v=np.array(q['rotationWorldToCamera'])@(X-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return v[:2]/v[2]*[W*fx,H*fy]+[W*cx,H*cy]
def err(a,rows):return np.concatenate([proj(xyz(a,k,b),D[z])-u for z,k,b,u in rows])
a0=[-44,184,-4,6.0,23,5];bounds=([-70,160,-25,3,15,-2],[-25,210,25,10,32,13])
a=least_squares(lambda a:err(a,rows),a0,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=350).x;e=np.linalg.norm(err(a,rows).reshape(-1,2),axis=1);L=[]
for z in O:
 b=least_squares(lambda x:err(x,[row for row in rows if row[0]!=z]),a,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=250).x;L.extend(np.linalg.norm(err(b,[row for row in rows if row[0]==z]).reshape(-1,2),axis=1))
r={'centerXZ':a[:2].tolist(),'eastNormalAngleDeg':float(a[2]),'equalColumnSpacingM':float(a[3]),'shaftTopY':float(a[4]),'shaftBottomY':float(a[5]),'shaftHeightM':float(a[4]-a[5]),'columnTopWorldM':[xyz(a,k,0).tolist() for k in range(4)],'columnBottomWorldM':[xyz(a,k,1).tolist() for k in range(4)],'medianFitPx':float(np.median(e)),'p90FitPx':float(np.percentile(e,90)),'medianLeaveOneCameraOutPx':float(np.median(L)),'p90LeaveOneCameraOutPx':float(np.percentile(L,90)),'observations':O,'limits':'Manual training-photo column centerline observations, regular row assumption; capitals, bases and column diameters still need actual geometry fit. Actual independent renderer required.'}
(p/'portico-fit-647-private.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='observations'},indent=2))
o=Image.new('RGB',(1000,860),(20,20,20));dr=ImageDraw.Draw(o)
for i,z in enumerate(O):
 im=Image.open(p/f'view-{z}.jpg').convert('RGB');d=ImageDraw.Draw(im)
 for k in range(4):
  t=proj(xyz(a,k,0),D[z]);b=proj(xyz(a,k,1),D[z]);d.line([tuple(t),tuple(b)],fill='#00ff90',width=3)
  for v in O[z][k]:
   if v is not None:d.ellipse((v[0]-2,v[1]-2,v[0]+2,v[1]+2),fill='white')
 a0i=im.crop((540,640,900,950)).resize((480,410));x=i%2*500;y=i//2*430;o.paste(a0i,(x,y+18));dr.text((x+5,y+3),str(z),fill='white')
o.save(p/'portico-fit-647-overlay-private.jpg',quality=95)
