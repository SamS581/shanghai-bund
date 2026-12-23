"""Rectify licensed photographs of the three iconic Bund landmarks for
historical night appearance. Daylight source detail fills cropped bases."""
from pathlib import Path
import sys,cv2,numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import distance_transform_edt
root=Path(sys.argv[1]);day=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
def rectify(n,srcpts,dstpts,size,outline,oc=()):
 im=np.array(ImageOps.exif_transpose(Image.open(root/f'{n:02d}.jpg')).convert('RGB'));h,w=im.shape[:2];S=np.array([w/1200,h/800]);W,H=size
 M=cv2.getPerspectiveTransform(np.float32(np.array(srcpts)*S),np.float32(dstpts))
 rgb=cv2.warpPerspective(im,M,(W,H),flags=cv2.INTER_CUBIC)
 mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(outline)*S).astype(np.int32)],255)
 for ring in oc:cv2.fillPoly(mask,[np.rint(np.array(ring)*S).astype(np.int32)],0)
 alpha=cv2.warpPerspective(mask,M,(W,H),flags=cv2.INTER_NEAREST)
 return rgb,alpha
def body(n,name,dayname,grid,srcpts,dstpts,outline,oc=()):
 d=np.array(Image.open(day/(dayname+'.webp')).convert('RGBA'));H,W=d.shape[:2];D=np.array([W/grid[0],H/grid[1]])
 rgb,alpha=rectify(n,srcpts,np.array(dstpts)*D,(W,H),outline,oc)
 dayrgb=d[:,:,:3].astype(np.float32);ok=(alpha>0)&(dayrgb.mean(2)>24)&(rgb.mean(2)>16)
 if ok.any():
  _,nearest=distance_transform_edt(~ok,return_indices=True);r=np.clip((rgb.astype(float)+10)/(dayrgb+10),.10,2.4)
  for k in range(3):
   z=r[:,:,k];z[~ok]=z[tuple(nearest)][~ok];r[:,:,k]=cv2.GaussianBlur(z.astype('float32'),(0,0),max(12,W*.05))
  base=np.clip(dayrgb*r,0,255)
 else:base=dayrgb*np.array([.8,.65,.40])
 dist=cv2.distanceTransform((alpha>0).astype(np.uint8),cv2.DIST_L2,3);a=np.clip(dist/max(22,W*.04),0,1)[:,:,None]
 result=np.rint(rgb*a+base*(1-a)).clip(0,255).astype(np.uint8)
 result[d[:,:,3]==0]=0;Image.fromarray(np.dstack((result,d[:,:,3]))).save(out/(name+'.webp'),quality=92,method=6);print(name,float((alpha>0).mean()))
# 2014 CC0 photograph, main east Customs frontage. Cropped base inferred.
body(3,'customs-night-body','customs-facade',(700,672),[(281,404),(542,499),(283,695),(529,736)],[(0,0),(699,0),(0,395),(699,395)],
 [(281,404),(542,499),(530,800),(279,800)], [[(400,699),(411,702),(414,800),(399,800)]])
# 2014 actual illuminated HSBC river-side colonnade, with cropped base.
body(1,'hsbc-night-body','hsbc-facade',(700,224),
 [(208,477),(806,556),(212,779),(798,805)],[(0,0),(699,0),(0,180),(699,180)],
 [(208,477),(806,556),(798,800),(212,800)], [[(537,650),(576,652),(575,800),(544,800)],[(338,745),(483,747),(506,800),(330,800)]])
# 2019 CC BY-SA4 night photograph, the narrow east face of Peace Hotel.
body(4,'peace-night-body','peace-facade',(299,700),[(668,327),(799,344),(665,747),(817,746)],[(0,0),(298,0),(0,699),(298,699)],
 [(668,327),(799,344),(817,739),(665,739)], [[(670,599),(697,596),(711,743),(687,743)],[(762,661),(800,663),(805,745),(765,745)]])
# Direct visible southeastern side of the Peace Hotel; no people/road included.
rgb,a=rectify(4,[(303,445),(668,327),(665,747),(309,705)],[(0,0),(1399,0),(1399,599),(0,599)],(1400,600),[(303,445),(668,327),(665,714),(309,700)], [[(307,664),(665,688),(666,747),(309,745)]])
rgb[a==0]=0;Image.fromarray(np.dstack((rgb,a))).save(out/'peace-night-south.webp',quality=91,method=6)
# Clock cube front and lower shaft observed in one CC0 2014 source.
rgb,a=rectify(2,[(467,171),(571,185),(575,284),(466,270)],[(0,0),(511,0),(511,511),(0,511)],(512,512),[(467,171),(571,185),(575,284),(466,270)])
# Clock diameter is independently documented at 5.4 m. The rectangular
# authored cube face is 10.4 x 10 m, so enforce that physical dial size.
# Surrounding stone is extended from the same image, not new architecture.
scaled=cv2.resize(rgb,(401,354),interpolation=cv2.INTER_CUBIC)
dy=(512-354)//2;dx=(512-401)//2;canvas=cv2.copyMakeBorder(scaled,dy,512-354-dy,dx,512-401-dx,cv2.BORDER_REFLECT_101)
Image.fromarray(canvas).save(out/'customs-clock-night.webp',quality=94,method=6)
rgb,a=rectify(2,[(484,300),(592,319),(593,401),(485,392)],[(0,0),(447,0),(447,511),(0,511)],(448,512),[(484,300),(592,319),(593,401),(485,392)])
Image.fromarray(rgb).save(out/'customs-clock-shaft-night.webp',quality=92,method=6)
# Actual upper tower masonry from the same Peace Hotel source. Distinct
# east-facing and visible south-facing sections are mapped to 3D tiers.
rgb,a=rectify(4,[(667,221),(779,240),(800,344),(665,327)],[(0,0),(639,0),(639,359),(0,359)],(640,360),[(667,221),(745,224),(779,240),(797,282),(800,344),(665,327)])
Image.fromarray(np.dstack((rgb,a))).save(out/'peace-night-crown.webp',quality=93,method=6)
rgb,a=rectify(4,[(593,265),(667,221),(665,327),(590,309)],[(0,0),(639,0),(639,359),(0,359)],(640,360),[(593,265),(610,232),(667,221),(665,327),(590,309)])
Image.fromarray(np.dstack((rgb,a))).save(out/'peace-night-crown-south.webp',quality=93,method=6)
# HSBC drum/crown from the 2014 CC0 view, cropped above its visible front.
rgb,a=rectify(1,[(339,397),(474,399),(519,518),(335,484)],[(0,0),(599,0),(599,359),(0,359)],(600,360),[(339,397),(474,399),(519,445),(519,518),(335,484)])
Image.fromarray(np.dstack((rgb,a))).save(out/'hsbc-night-crown.webp',quality=92,method=6)
