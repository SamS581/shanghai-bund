"""Remove sky from the overlapping Gothic-row capture masks before
depth-tested projection. Coordinates refer to exact 960x540 raw SfM frames."""
import sys,json,cv2,numpy as np
from PIL import Image
from pathlib import Path
import pycolmap as c
sfm=Path(sys.argv[1]);root=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
camera=next(iter(c.Reconstruction(str(sfm)).cameras.values()));f,cx,cy,k=camera.params
# Manually traced masonry silhouettes, omitting sky and foreground visitors.
rings={
61:[(0,190),(64,173),(123,184),(163,128),(183,115),(204,124),(211,124),(265,60),(277,78),(297,46),(305,102),(365,125),(381,74),(399,60),(399,0),(960,0),(960,540),(351,540),(340,432),(199,432),(196,446),(146,442),(143,480),(0,480)],
89:[(0,30),(155,183),(160,217),(235,174),(249,153),(272,190),(267,214),(345,211),(400,139),(448,178),(448,204),(475,204),(480,146),(487,132),(492,190),(575,90),(708,116),(724,130),(778,165),(789,110),(840,128),(912,160),(960,160),(960,540),(0,540)],
91:[(0,35),(89,37),(218,228),(233,184),(241,199),(249,228),(266,220),(332,155),(362,191),(361,215),(447,210),(495,136),(540,166),(545,202),(567,123),(576,153),(594,171),(651,80),(801,121),(803,96),(882,150),(893,91),(960,105),(960,540),(0,540)],
93:[(0,265),(52,243),(104,239),(157,215),(204,191),(268,158),(295,153),(385,230),(421,222),(457,240),(463,213),(477,258),(495,220),(526,155),(565,168),(594,205),(652,170),(673,120),(685,63),(725,66),(778,89),(792,0),(960,0),(960,540),(0,540)]
}
def mask_for(i,w,h):
 scale=np.array([w/960,h/540]);K=np.array([[f*w/camera.width,0,cx*w/camera.width],[0,f*w/camera.width,cy*w/camera.width],[0,0,1.]])
 raw=np.zeros((h,w),np.uint8);cv2.fillPoly(raw,[np.rint(np.array(rings[i])*scale).astype('int32')],255)
 maps=cv2.initUndistortRectifyMap(K,np.array([k,0,0,0,0]),None,K,(w,h),cv2.CV_32FC1)
 return cv2.remap(raw,*maps,cv2.INTER_NEAREST)>0
stats=json.load(open(root/'dense-results.json'))
for row in stats:
 i=row['reference'];p=root/f'dense-{i}.npz';q=dict(np.load(p))
 if i in rings:
  H,W=q['valid'].shape;m=mask_for(i,W,H)
  q['wall']&=m;q['mask']=q['wall']|q['ground'];q['valid']&=q['mask']
  row.update(masked_pixels=int(q['mask'].sum()),support_pixels=int(q['valid'].sum()),support_fraction=float(q['valid'].sum()/max(1,q['mask'].sum())))
 np.savez_compressed(out/p.name,**q)
(out/'dense-results.json').write_text(json.dumps(stats,indent=2))
# Apply the silhouette to the two previous source textures without
# altering their committed geometry. Alpha-tested source depth also
# excludes those sky fragments in the new projective renderer.
for i in [61,91]:
 p=Path('public/video')/f'south-walk-{i}.webp';im=np.array(Image.open(p).convert('RGBA'));h,w=im.shape[:2];m=mask_for(i,w,h);im[~m,3]=0;im[im[:,:,3]==0,:3]=0;Image.fromarray(im).save(p,quality=90,method=6)
print([(r['reference'],r['support_fraction']) for r in stats])
