"""Fit the visible octagonal upper HSBC drum using actual calibrated
native photographic wall/cornice silhouette limits. Model eight planar
faces, not generic cylinder. Manual corners/extents are approximate;
leave one camera out, retain actual source geometry distinction."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
p=Path('quality-pilot-387/hsbc-dome-619');D={int(q['key'].replace('view-','')):q for q in json.load(open(p/'manifest.json'))['sources']};roof=json.load(open(p/'dome-fit-620-private.json'))
# Upper wall edge and lower horizontal masonry cornice actual silhouette 
# extents (left X,Y,right X,Y), avoid 80/110 foliage-obscured bases.
O={
135:{'top':[507.5,619,694.5,615],'bottom':[498,663,699.5,662.5]},
160:{'top':[502,619,698,616],'bottom':[497,664.5,700,662.5]},
190:{'top':[504.5,613.5,696,623.5],'bottom':[502.5,657,698.5,662.5]},
220:{'top':[508.5,625,683.5,621],'bottom':[508.5,665,689.5,661.5]},
250:{'top':[520,610,662.5,613],'bottom':[512.5,641,668.5,645]},
280:{'top':[533,613,654.5,614.5],'bottom':[531,635,658.5,641.5]}
}
def project(P,q):
 v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return v[:,:2]/v[:,2:]*[W*fx,H*fy]+[W*cx,H*cy]
def ring(a,k):
 x,z,phase,rTop,rBot,top,bot=a;th=np.arange(8)*np.pi/4+np.deg2rad(phase);r=rTop if k=='top' else rBot;y=top if k=='top' else bot
 return np.stack([x+r*np.cos(th),np.full(8,y),z+r*np.sin(th)],axis=1)
def predict(a,z,k):
 uv=project(ring(a,k),D[z]);i=np.argmin(uv[:,0]);j=np.argmax(uv[:,0]);return np.r_[uv[i],uv[j]]
def residual(a,keys):
 # weak alignment prior to independently measured upper dome axis.
 return np.concatenate([*[predict(a,z,k)-v for z in keys for k,v in O[z].items()],[(a[0]-roof['centerXZ'][0])/.6,(a[1]-roof['centerXZ'][1])/.6]])
a0=[*roof['centerXZ'],12,10.4,10.7,35.7,29.8];bounds=([-59,179,-25,7.5,7.5,33,25],[-50,190,40,13.5,13.5,40,34])
fits=[]
for phase in [-20,-7,7,20,33]:
 x=a0.copy();x[2]=phase;fits.append(least_squares(lambda a:residual(a,list(O)),x,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=200))
a=min(fits,key=lambda q:q.cost).x;e=np.abs(residual(a,list(O))[:-2]);L=[]
for z in O:
 b=least_squares(lambda q:residual(q,[k for k in O if k!=z]),a,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=200).x;L.extend(np.abs(residual(b,[z])[:-2]))
r={'centerXZ':a[:2].tolist(),'cornerPhaseDeg':float(a[2]),'topCircumradiusM':float(a[3]),'bottomCircumradiusM':float(a[4]),'topY':float(a[5]),'bottomY':float(a[6]),'topCornersWorldM':ring(a,'top').tolist(),'bottomCornersWorldM':ring(a,'bottom').tolist(),'medianEdgeFitPx':float(np.median(e)),'p90EdgeFitPx':float(np.percentile(e,90)),'medianLeaveOneCameraOutPx':float(np.median(L)),'p90LeaveOneCameraOutPx':float(np.percentile(L,90)),'observations':O,'limits':'Model octagonal drum fit to approximate actual outer silhouette corners; shape/phase less constrained than individual features. Cornices and pilasters modeled separately, compare actual independent views.'}
(p/'drum-fit-639-private.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('observations','topCornersWorldM','bottomCornersWorldM')},indent=2))
from PIL import Image,ImageDraw
out=Image.new('RGB',(990,700),(20,20,20));dr=ImageDraw.Draw(out)
for i,z in enumerate(O):
 im=Image.open(p/f'view-{z}.jpg').convert('RGB');d=ImageDraw.Draw(im);top=project(ring(a,'top'),D[z]);bot=project(ring(a,'bottom'),D[z]);d.line([tuple(q) for q in np.vstack([top,top[:1]])],fill='#00ff90',width=2);d.line([tuple(q) for q in np.vstack([bot,bot[:1]])],fill='#ffbf00',width=2)
 for x,y in zip(top,bot):d.line([tuple(x),tuple(y)],fill='#08e5ff',width=1)
 for k,xy in O[z].items():
  for j in (0,2):x,y=xy[j:j+2];d.ellipse((x-2,y-2,x+2,y+2),fill='#ffffff')
 im=im.crop((470,545,730,700)).resize((330,270));x=i%3*330;y=i//3*350;out.paste(im,(x,y+22));dr.text((x+5,y+3),str(z),fill='white')
out.save(p/'drum-fit-639-overlay-private.jpg',quality=96)
