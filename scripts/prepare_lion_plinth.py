"""Rectify the stone pedestal face on the March 2026 north lion footage."""
import cv2,numpy as np,sys
from PIL import Image
im=cv2.imread(sys.argv[1]);h,w=im.shape[:2]
p=(np.float32([(379,286),(571,297),(571,357),(379,357)])*[w/640,h/360]).astype(np.float32)
M=cv2.getPerspectiveTransform(p,np.float32([[0,0],[511,0],[511,191],[0,191]]))
tex=cv2.warpPerspective(im,M,(512,192),flags=cv2.INTER_CUBIC)
Image.fromarray(cv2.cvtColor(tex,cv2.COLOR_BGR2RGB)).save('public/materials/hsbc-lion-plinth.webp',quality=94,method=6)
