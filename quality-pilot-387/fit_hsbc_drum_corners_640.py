"""Refine the octagonal upper drum from actual corresponding visible
pilaster junctions, not simply silhouette. Manually observed upper underside
and lower cornice corner seams in native training photos; retain measured
axis prior and compare leave-one-camera-out. No heldout image used."""
import numpy as np,json
from scipy.optimize import least_squares
from pathlib import Path
p=Path('quality-pilot-387/hsbc-dome-619');D={int(q['key'].replace('view-','')):q for q in json.load(open(p/'manifest.json'))['sources']};r=json.load(open(p/'drum-fit-639-private.json'));roof=json.load(open(p/'dome-fit-620-private.json'))
# Visible junctions tracked in indexed projection overlay. The ring is
# symmetrical; vertex IDs follow fitted phase + i*45deg.
O={
135:{0:([520,611],[519,658]),7:([588,603],[588,645]),6:([669,608],[670,650])},
160:{0:([539,605],[537,651]),7:([618,601],[618,645]),6:([686,615],[688,655])},
190:{0:([566,604],[565,650]),7:([645,610],[646,653]),1:([509,616],[507,663]),6:([692,627],[693,663])},
220:{0:([591,605],[590,648]),7:([654,612],[655,649]),1:([526,615],None),6:([682,627],[683,660])}
}
def xyz(a,k,band):
 x,z,phase,Rtop,Rbottom,yt,yb=a;th=np.deg2rad(phase)+k*np.pi/4;rr=Rtop if band==0 else Rbottom;y=yt if band==0 else yb
 return np.array([x+rr*np.cos(th),y,z+rr*np.sin(th)])
def proj(X,q):
 v=np.array(q['rotationWorldToCamera'])@(X-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return v[:2]/v[2]*[W*fx,H*fy]+[W*cx,H*cy]
rows=[(z,j,i,np.array(v)) for z,points in O.items() for j,pair in points.items() for i,v in enumerate(pair) if v is not None]
def err(a,rows):
 return np.concatenate([*[proj(xyz(a,k,b),D[z])-u for z,k,b,u in rows],[(a[0]-roof['centerXZ'][0])/.7,(a[1]-roof['centerXZ'][1])/.7]])
a0=[*r['centerXZ'],r['cornerPhaseDeg'],r['topCircumradiusM'],r['bottomCircumradiusM'],r['topY'],r['bottomY']];bounds=([-58,181,0,7.5,7.5,32,25],[-51,189,45,13.5,13.5,39,34])
a=least_squares(lambda a:err(a,rows),a0,bounds=bounds,loss='soft_l1',f_scale=2.4,max_nfev=300).x;e=np.linalg.norm(err(a,rows)[:-2].reshape(-1,2),axis=1);L=[]
for z in O:
 b=least_squares(lambda x:err(x,[row for row in rows if row[0]!=z]),a,bounds=bounds,loss='soft_l1',f_scale=2.4,max_nfev=250).x;L.extend(np.linalg.norm(err(b,[row for row in rows if row[0]==z])[:-2].reshape(-1,2),axis=1))
r2={'centerXZ':a[:2].tolist(),'cornerPhaseDeg':float(a[2]),'topCircumradiusM':float(a[3]),'bottomCircumradiusM':float(a[4]),'topY':float(a[5]),'bottomY':float(a[6]),'topCornersWorldM':[xyz(a,k,0).tolist() for k in range(8)],'bottomCornersWorldM':[xyz(a,k,1).tolist() for k in range(8)],'medianFitPx':float(np.median(e)),'p90FitPx':float(np.percentile(e,90)),'medianLeaveOneCameraOutPx':float(np.median(L)),'p90LeaveOneCameraOutPx':float(np.percentile(L,90)),'observations':O,'limits':'Actual corresponding manually observed pilaster seams, constrained octagon, no heldout source; corner selection approximate.'}
(p/'drum-corner-fit-640-private.json').write_text(json.dumps(r2,indent=2));print(json.dumps({k:v for k,v in r2.items() if k not in ('observations','topCornersWorldM','bottomCornersWorldM')},indent=2))
from PIL import Image,ImageDraw
out=Image.new('RGB',(960,680),(25,25,25));d=ImageDraw.Draw(out)
for i,z in enumerate(O):
 im=Image.open(p/f'view-{z}.jpg').convert('RGB');dr=ImageDraw.Draw(im);C=np.array([a[0],a[5],a[1]]);cv=np.array(D[z]['cameraWorldM']);v=[]
 for k in range(8):
  X=xyz(a,k,0);v.append((X[[0,2]]-C[[0,2]])@(cv[[0,2]]-C[[0,2]])>0)
 for k in range(8):
  if not v[k]:continue
  u=proj(xyz(a,k,0),D[z]);b=proj(xyz(a,k,1),D[z]);dr.line([tuple(u),tuple(b)],fill='#00edff',width=2)
  j=(k+1)%8
  if v[j]:dr.line([tuple(u),tuple(proj(xyz(a,j,0),D[z]))],fill='#00ff90',width=2);dr.line([tuple(b),tuple(proj(xyz(a,j,1),D[z]))],fill='#ffbf00',width=2)
  if k in O[z]:
   for q in O[z][k]:
    if q is not None:dr.ellipse((q[0]-2,q[1]-2,q[0]+2,q[1]+2),fill='white')
 im=im.crop((480,565,720,695)).resize((480,260));x=i%2*480;y=i//2*340;out.paste(im,(x,y+22));d.text((x+5,y+3),str(z),fill='white')
out.save(p/'drum-corners-640-overlay-private.jpg',quality=95)
