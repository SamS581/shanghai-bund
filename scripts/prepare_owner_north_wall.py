"""Rectify an unobstructed decorative flower-wall sample from owner-authorized
IMG_4228. The repeated material is an appearance sample, not a measured map
of the individual 2025 decorative motifs; do not distribute the original."""
from PIL import Image,ImageOps,ImageEnhance
import pillow_heif,cv2,numpy as np,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('photo',type=Path);a=p.parse_args()
pillow_heif.register_heif_opener();im=ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB')
src=np.float32([[248,792],[430,787],[430,836],[248,841]])*np.float32([im.width/1600,im.height/1200]);dst=np.float32([[0,0],[639,0],[639,175],[0,175]])
out=cv2.warpPerspective(np.array(im),cv2.getPerspectiveTransform(src,dst),(640,176))
tex=ImageEnhance.Brightness(Image.fromarray(out)).enhance(1.35)
tex.save('public/materials/owner-north-flowerwall-2025.webp',quality=90)
