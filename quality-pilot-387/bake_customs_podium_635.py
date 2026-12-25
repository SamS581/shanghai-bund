"""Rectify actual near-frontal original training photo of the podium masonry
including east panel and two pier bodies. Actual carved stone appearance;
day albedo inferred from known real daytime stone color, not measured BRDF.
Keep UV orientation fixed with physical east-facing geometry."""
import cv2,numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'customs-podium-635';d.mkdir(exist_ok=True);src=p/'customs-north-clock-598/view-100.jpg';A=np.array(Image.open(src).convert('RGB'));spec={
 'east-panel':([(659.2,683.4),(557.2,683.4),(557.2,722.2),(659.2,722.2)],(512,224)),
 'south-pier':([(558,681),(531,681),(531,724.2),(557,723.5)],(192,384)),
 'north-pier':([(684,678),(659,680),(659,722.5),(685,721.5)],(192,384))
}
rep={};o=Image.new('RGB',(900,420),(22,22,22));dr=ImageDraw.Draw(o)
for i,(k,(q,sz)) in enumerate(spec.items()):
 W,H=sz;T=cv2.getPerspectiveTransform(np.array(q,'f4'),np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4'));rgb=cv2.warpPerspective(A,T,(W,H),flags=cv2.INTER_CUBIC);yy,xx=np.mgrid[:H,:W];u=(xx+.5)/W;v=(yy+.5)/H;alpha=np.clip(np.minimum.reduce([u,1-u,v,1-v])/.025,0,1)
 # Actual material has small illumination differences. Estimate day stone
 # albedo from real CC0 daytime material color of same building (615).
 a=rgb.astype('f4')/255.;lum=a@np.array([.2126,.7152,.0722]);valid=(alpha>.9)&(lum>np.percentile(lum[alpha>.9],35))&(lum<np.percentile(lum[alpha>.9],85));med=np.median(a[valid],axis=0);gain=np.clip(np.array([.48,.45,.40])/np.maximum(med,.10),.70,1.8)
 day=np.clip(a*gain,0,1);rgba=np.dstack([rgb,np.uint8(alpha*255)]);al=np.dstack([np.uint8(day*255),np.uint8(alpha*255)]);Image.fromarray(rgba).save(d/f'{k}-dusk.png');Image.fromarray(al).save(d/f'{k}-albedo.png')
 im=Image.fromarray(rgba);im.thumbnail((300,390));o.paste(im,(i*300+(300-im.width)//2,22),im);dr.text((i*300+5,4),k,fill='white')
 rep[k]={'source':'customs-north-clock-598/view-100, Mapillary CC BY-SA4.0', 'sourceQuadPx':q,'atlasSize':list(sz),'nativeSourceStoneMedianSRGB':med.tolist(),'dayAlbedoGain':gain.tolist(),'supportedTexels':int((alpha>.05).sum())}
rep['limits']='Authentic static podium front sampled from original-resolution training view. Day reflectance approximated from same building observed daylight masonry, side/back unobserved, no independent holdout used.';(d/'bake-report-private.json').write_text(json.dumps(rep,indent=2));o.save(d/'atlas-preview-private.jpg',quality=95);print(json.dumps(rep,indent=2))
