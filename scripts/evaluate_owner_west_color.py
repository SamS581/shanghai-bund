"""Cross-camera owner daylight color evaluation on matched supported 3D
surface pixels; validation photograph colors never used by the source warp.
Private input/output. Pose fitting used SIFT correspondences from both."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('owner-west-day-private');meta=json.load(open(p/'manifest.json'));origin=np.array(meta['origin']);west=json.load(open('west-surfaces-strict/west-photo-manifest.json'));rows=[]
def sample(rgb,depth,R,C,K,P,maxD,baseTol=.8,rtol=.035):
 h,w=depth.shape;H,W=rgb.shape[:2];pc=(P-C)@R.T;z=pc[...,2];u=pc[...,0]/np.maximum(z,.1)*K[0,0]+K[0,2]-.5;v=pc[...,1]/np.maximum(z,.1)*K[1,1]+K[1,2]-.5
 u=u.astype(np.float32);v=v.astype(np.float32);d=cv2.remap(depth,u*w/W,v*h/H,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);a=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 ok=(z>18)&(z<maxD)&(a[...,3]>245)&(d>0)&(abs(d-z)<np.maximum(baseTol,z*rtol));return a[:,:,:3].astype(float)/255,ok
def load(id):
 q=np.load(p/(id+'-depth.npz'));rgb=np.array(Image.open(p/(id+'.webp')).convert('RGBA'));return q,rgb
sheet=Image.new('RGB',(1400,770),(225,225,225));draw=ImageDraw.Draw(sheet)
for j,(src,test) in enumerate([('IMG_4269','IMG_4271'),('IMG_4273','IMG_4274')]):
 s,si=load(src);t,ti=load(test);D=t['depth'];H,W=ti.shape[:2];h,w=D.shape
 yy,xx=np.meshgrid(np.arange(h)+.5,np.arange(w)+.5,indexing='ij');K=t['K'].astype(float);K[0,:]*=w/W;K[1,:]*=h/H;ray=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);P=(ray*D[...,None])@t['R']+t['C']
 actual,valid=sample(si,s['depth'],s['R'],s['C'],s['K'],P,150,1.4,.045)
 target=cv2.resize(ti,(w,h),interpolation=cv2.INTER_AREA);valid&=(D>0)&(target[...,3]>245)
 dst=np.zeros((h,w,3),float);covered=np.zeros((h,w),bool)
 for q in sorted(west['sources'],key=lambda v:np.linalg.norm(np.array(v['cameraWorldM'])-t['C']))[:8]:
  rgb=np.asarray(Image.open(Path('west-surfaces-strict')/q['colorFile']).convert('RGBA'));depth=np.asarray(Image.open(Path('west-surfaces-v2')/q['depthFile']).convert('RGBA'));d=(depth[:,:,0].astype(np.float32)*256+depth[:,:,1])/65535*150;d[depth[:,:,3]<128]=0
  H2,W2=rgb.shape[:2];fx,fy,cx,cy=q['intrinsicsNormalized'];K2=np.array([[fx*W2,0,cx*W2],[0,fy*H2,cy*H2],[0,0,1]])
  col,ok=sample(rgb,d,np.array(q['rotationWorldToCamera']),np.array(q['cameraWorldM']),K2,P,150,1.4,.045);ok&=~covered
  lum=col@np.array([.299,.587,.114]);relit=np.clip(np.power(np.maximum(0,.85*col+.15*lum[...,None]),.8)*[1.01,1.02,1.04],0,1);dst[ok]=relit[ok];covered|=ok
 common=valid&covered;truth=target[:,:,:3]/255
 row={'trainingSource':j,'validationSource':j,'validationStaticPixels':int(((D>0)&(target[...,3]>245)).sum()),'sourceSharedPixels':int(valid.sum()),'bothMethodsPixels':int(common.sum()),'inferredDuskToDayMAE':float(abs(dst-truth)[common].mean()) if common.any() else None,'actualDayProjectionMAE':float(abs(actual-truth)[common].mean()) if common.any() else None}
 rows.append(row);print(row,flush=True)
 for i,(lab,col) in enumerate([('Validation reference',np.where(common[...,None],truth,.25)),('Inferred dusk-to-day',np.where(common[...,None],dst,.25)),('Actual daylight transfer',np.where(common[...,None],actual,.25))]):
  im=Image.fromarray(np.uint8(np.clip(col*255,0,255))).resize((460,345));sheet.paste(im,(i*466,j*385));draw.text((i*466+4,j*385+355),lab,fill='black')
sheet.save('owner-private-west-day-comparison.jpg',quality=93)
json.dump({'rows':rows,'limits':'Private actual color comparison using fitted poses and corresponding geometry support. Both validation photos have pose correspondences, but their colors excluded from transfer. Geometry depth used in visibility mask; not a full independent reconstruction metric.'},open('owner-west-day-private/color-evaluation.json','w'),indent=2)
