"""Rectify selected building fronts from David Zhang's 2019 CC BY-SA panorama.

The point coordinates are in the Wikimedia 3840px preview grid; convert to
original image coordinates before resampling. Mask observed plants, surrounding
buildings and sky. Lower walls obscured by trees use the already-attributed day
maps color scaled to match night; they are estimates, not captured illumination.
"""
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
from pathlib import Path
import sys
Image.MAX_IMAGE_PIXELS=None
src=Image.open(sys.argv[1]);src.draft('RGB',(12000,1800));src.load()
root=Path('public/facades')
# Each source box is (west image edge, top, east edge, bottom). Per-photo
# polygon coordinates are traced on the actual 3840x574 panorama preview.
specs={
 'communications':((1531,315,1610,390),[(1533,333),(1544,332),(1544,326),(1548,326),(1548,333),(1566,334),(1566,324),(1571,324),(1571,318),(1577,318),(1577,315),(1583,315),(1583,321),(1587,321),(1587,329),(1592,334),(1601,334),(1601,329),(1608,329),(1608,388),(1533,388)],374),
 'russo':((1686,350,1789,391),[(1688,358),(1700,355),(1702,352),(1708,352),(1714,356),(1770,356),(1776,352),(1783,352),(1789,356),(1789,388),(1688,388)],369),
 'palace':((2006,341,2074,393),[(2008,349),(2022,346),(2044,344),(2073,342),(2073,390),(2008,390)],378),
}
for key,(box,polygon,occluded) in specs.items():
    left,top,right,bottom=box
    fac=src.width/3840
    w=384;h=round(w*(bottom-top)/(right-left))
    photo=src.crop(tuple(round(v*fac) for v in box)).resize((w,h),Image.Resampling.LANCZOS)
    actual=np.asarray(photo).astype(float)
    mask=Image.new('L',(w,h));draw=ImageDraw.Draw(mask)
    draw.polygon([((x-left)*w/(right-left),(y-top)*h/(bottom-top)) for x,y in polygon],fill=255)
    alpha=np.asarray(mask.filter(ImageFilter.GaussianBlur(.7))).astype(float)/255
    # Lower foliage is not a building texture. Fade all obscured lower rows
    # to the existing photographed geometry and keep upper windows intact.
    yy=np.linspace(top,bottom,h)[:,None]; fade=np.clip((occluded+4-yy)/8,0,1)
    rgb=actual*.90
    observed=alpha*fade
    day=Image.open(root/(key+'-facade.webp')).convert('RGBA').resize((w,h),Image.Resampling.LANCZOS)
    dayarr=np.asarray(day).astype(float)
    fallback=(dayarr[:,:,:3]*np.array([1.22,.91,.47]) + np.array([18,7,0])).clip(0,255)
    # The original day alpha defines the unobserved lower outline; visible
    # upper outline is traced directly from the night image.
    blended=(rgb*observed[:,:,None]+fallback*(1-observed[:,:,None])).clip(0,255)
    out_alpha=np.maximum(observed,np.asarray(day)[:,:,3]/255* np.clip((yy-occluded+4)/8,0,1))
    out=np.dstack([blended,out_alpha*255]).astype('uint8')
    Image.fromarray(out,'RGBA').save(root/(key+'-panorama-night.webp'),quality=88,method=6)
    print(key, (w,h), round(float(np.mean(observed>.5)),3))
