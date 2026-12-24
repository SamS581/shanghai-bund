"""Tower-local actual day/night texture registration. Two sphere centers
fit a 2D similarity in each separately calibrated *training* photograph.
The small upper observation deck is reserved as a third geometric check.
This is not a global camera recalibration; no source photos or identifiers
are needed in the public summary. Source-specific details are private.
"""
import json,ctypes
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);data=np.load('pearl-313/pearl-model.npz');P=data['vertices'];F=np.ascontiguousarray(data['triangles'],'u4');axis=np.array([883.4889083593732,-251.6992518569958])
anchor=np.array([[axis[0],275.0576844624626,axis[1]],[axis[0],95.19464757355503,axis[1]],[axis[0],346.2675803175229,axis[1]]])
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
out=Path('alternate-pearl-316-private');records=json.load(open(out/'source-audit.json'))
# Locally measured landmarks in the training crops. Coordinates are relative
# to the private audit crop: upper sphere, lower sphere, reserved small deck.
labels={mode:{int(k):v for k,v in rows.items()} for mode,rows in json.load(open(out/'labels-private.json')).items()}
sources={'dayOvercast':[],'dayClear':[],'nightCyan':[],'nightPink':[]};results=[];tiles=[]
for mode,root in [('day',Path('daypearl-306-private')),('night',Path('nightpearl-private'))]:
 m=json.load(open(root/'manifest.json'));O=np.array(m['worldOriginM']);rows=[q for q in m['views'] if q['role']=='train']
 for i,xy in labels[mode].items():
  q=rows[i];assert q['role']=='train';r=next(r for r in records if r['mode']==mode and r['ordinal']==i);x0,y0,x1,y1=r['crop'];actual=np.array(xy,dtype=float)+[x0,y0]
  C=np.array(q['cameraWorldM']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.array(q['K']);T=np.array(q['translation']);W,H=q['size']
  def proj(X):
   pc=(X-O)@R.T+T;d=pc[:,2];return pc[:,:2]/d[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]],d
  model,_=proj(anchor);u=model[1]-model[0];v=actual[1]-actual[0];z=complex(*v)/complex(*u);A=np.array([[z.real,-z.imag],[z.imag,z.real]]);B=actual[0]-A@model[0];scale=abs(z)
  error0=float(np.linalg.norm(model[2]-actual[2]));error1=float(np.linalg.norm(A@model[2]+B-actual[2]))
  # Reject poor local geometric transfer independently of color.
  accepted=error1<10 and error1<error0 and .7<scale<1.35
  result={'mode':mode,'ordinal':i,'priorReservedErrorPx':error0,'registeredReservedErrorPx':error1,'scale':scale,'accepted':accepted};results.append(result)
  uv,d=proj(P);a0=np.floor(uv.min(0)).astype(int)-5;a1=np.ceil(uv.max(0)).astype(int)+6;w,h=(a1-a0).tolist();pp=np.ascontiguousarray(np.column_stack([uv-a0,d]),'f4');depth=np.full((h,w),np.inf,'f4');col=np.zeros((h,w,3),'f4');rgb0=np.ones_like(P);lib.render_color(pp.ctypes.data,rgb0.ctypes.data,F.ctypes.data,len(F),w,h,depth.ctypes.data,col.ctypes.data)
  V,U=np.mgrid[0:h,0:w].astype('f4');src=np.stack([U+a0[0],V+a0[1]],-1)@A.T+B;X,Y=np.moveaxis(src.astype('f4'),-1,0);img=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'));photo=cv2.remap(img,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  stem=Path(q['name']).stem;mp=root/'train/masks'/(stem+'.png')
  if not mp.exists():mp=root/'train/masks'/(q['name']+'.png')
  orig=np.asarray(Image.open(mp).convert('L'));m2=cv2.remap(orig,X,Y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
  hit=np.isfinite(depth);valid=hit&(m2>180)&(X>=0)&(X<W)&(Y>=0)&(Y<H);valid&=cv2.erode(np.uint8(hit),np.ones((3,3),np.uint8))>0;result['towerPixels']=int(hit.sum());result['supportedPixels']=int(valid.sum())
  I=img[y0:y1,x0:x1].copy();contours,_=cv2.findContours(hit.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  for contour in contours:
   points=(contour[:,0,:]+a0)@A.T+B-[x0,y0];cv2.polylines(I,[np.rint(points).astype('i4')],True,(80,255,80),1)
  tiles.append((mode,i,I,accepted,error0,error1))
  if not accepted or valid.sum()<180:continue
  depth16=np.zeros((h,w),'u2');depth16[valid]=np.rint(np.clip(depth[valid]/1600,0,1)*65535).astype('u2')
  name=f'pearl-{mode}-{i:02d}';photoFile=name+'.webp';depthFile=name+'-depth.png';Image.fromarray(np.dstack([photo,np.uint8(valid)*255]),'RGBA').save(out/photoFile,quality=96,method=3);Image.fromarray(np.dstack([np.uint8(depth16>>8),np.uint8(depth16),np.zeros((h,w),'u1'),np.uint8(valid)*255]),'RGBA').save(out/depthFile,compress_level=4)
  variant=('dayOvercast' if q.get('provenance')=='public' else 'dayClear') if mode=='day' else ('nightPink' if i in [4,6] else 'nightCyan')
  sources[variant].append({'id':name,'colorFile':photoFile,'depthFile':depthFile,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':T.tolist(),'intrinsicsNormalized':[K[0,0]/w,K[1,1]/h,(K[0,2]-a0[0]+.5)/w,(K[1,2]-a0[1]+.5)/h],'supportedPixels':int(valid.sum())})
for mode in ['day','night']:
 data2=[r for r in tiles if r[0]==mode];w=175;h=330;sheet=Image.new('RGB',(w*5,h*((len(data2)+4)//5)),(30,30,30));D=ImageDraw.Draw(sheet)
 for j,(_,i,I,ok,e0,e1) in enumerate(data2):
  patch=Image.fromarray(I);patch.thumbnail((w-5,h-44));x=(j%5)*w;y=(j//5)*h;sheet.paste(patch,(x+(w-patch.width)//2,y+38));D.text((x+4,y+5),f'{mode} {i}: {e0:.1f} → {e1:.1f}px',fill='white');D.text((x+4,y+20),'accepted' if ok else 'rejected',fill='white')
 sheet.save(out/(mode+'-corrected.jpg'),quality=92)
(out/'localized-source-manifest.json').write_text(json.dumps(sources,indent=2));(out/'localized-validation-private.json').write_text(json.dumps(results,indent=2))
report={}
for mode in ['day','night']:
 rr=[r for r in results if r['mode']==mode];ok=[r for r in rr if r['accepted']];report[mode]={'tested':len(rr),'accepted':len(ok),'reservedBeforeMedianPx':float(np.median([r['priorReservedErrorPx'] for r in ok])) if ok else None,'reservedAfterMedianPx':float(np.median([r['registeredReservedErrorPx'] for r in ok])) if ok else None,'actualSupportedPixels':sum(r['supportedPixels'] for r in ok)}
report['variants']={k:{'sources':len(v),'supportedPixels':sum(r['supportedPixels'] for r in v)} for k,v in sources.items()};report['limits']='Train-only local two-anchor similarity, reserved third landmark only. No global pose correction, no whole-photo novel-view proof yet. Private user photos/pose details not published.';(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
