"""Compare whole-photo independent Customs captures with fixed window-plane
regions and roof regions projected solely from training geometric fit.
No candidate-dependent selection. Actual roof background and city context
remain in area metrics; not a full photorealism claim."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'customs-main-holdouts-667';m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));b=json.load(open(p/'customs-front-661/main-body-corners-671-private.json'));r=json.load(open(p/'customs-front-661/roof-pavilions-683-private.json'))['pavilions'];C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);poly=np.array([[-1,-.7],[-.7,-1],[.7,-1],[1,-.7],[1,.7],[.7,1],[-.7,1],[-1,.7]])
cases=json.load(open(d/'cases-private.json'));rows=[];o=Image.new('RGB',(1050,720),'#222');dr=ImageDraw.Draw(o)
def proj(X,q):
 v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;f=.5/np.tan(np.deg2rad(q['fov']/2));return (v[:,:2]/v[:,2:]*f+.5)*q['imageSize'][0]
for i,q in enumerate(cases):
 k=q['key'];files=[d/(k+'-ref.png'),d/'body679'/(k+'-oidn.png'),d/'roof687'/(k+'-oidn.png')];A=[np.asarray(Image.open(z).convert('RGB'),dtype='f4')/255 for z in files];win=np.asarray(Image.open(d/(k+'-roi.png')))>127;roof=np.zeros(win.shape,'u1')
 for key,v in r.items():
  par=v['parameters'];X=C+E*(par[0]+poly[:,0]*par[2])[:,None]+N*(par[1]+poly[:,1]*par[3])[:,None];P=np.concatenate([np.column_stack([X[:,0],np.full(8,z),X[:,1]]) for z in par[4:6]],0);uv=proj(P,q);cv2.fillConvexPoly(roof,cv2.convexHull(np.round(uv).astype('i4')),255)
 roof=cv2.dilate(roof,np.ones((9,9),'u1'))>0
 masks={'fixedWindowPlaneROI':win,'trainingProjectedRoofPavilions':roof}
 if (d/(k+'-visible-mask.png')).exists():masks['referenceVisibleArchitecture']=win&(np.asarray(Image.open(d/(k+'-visible-mask.png')).convert('L'))>127)
 for lab,mask in masks.items():
  e=[float(np.mean(abs(a[mask]-A[0][mask]))) for a in A[1:]];rows.append(dict(case=k,region=lab,pixels=int(mask.sum()),baselineRGBMAE=e[0],candidateRGBMAE=e[1],relativeReduction=1-e[1]/e[0]))
 z=win|roof;y,x=np.where(z);box=(max(0,int(x.min())-14),max(0,int(y.min())-20),min(512,int(x.max())+14),min(512,int(y.max())+15))
 for j,(f,label) in enumerate(zip(files,['Independent actual photo','Full old-height body','Measured roof + aligned body'])):
  im=Image.open(f).convert('RGB').crop(box);im.thumbnail((350,220));o.paste(im,(350*j+(350-im.width)//2,240*i+19));dr.text((350*j+5,240*i+3),label+' '+k,fill='white')
o.save(d/'roof687-comparison-private.jpg',quality=94);(d/'roof687-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed projected geometry ROIs and independent actual photographs. Visible roof includes actual sky/distant context; no candidate-dependent mask.'},indent=2));print(json.dumps(rows,indent=2))
