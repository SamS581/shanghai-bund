"""Actual independent reserve rendering comparison of source-supported
physical depth-varying distant city surface. Independent camera anchor
corrections were established without these target surfaces."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,binary_dilation
from reconstruct_signal_northern_multiview_surface_2004 import R,C,cs,proj,transform
D=json.load(open(R/'northern-wide-multiview-contiguous-mesh-private.json'));W=np.asarray(D['vertices'])[:,[0,2,1]]*[1,1,-1];faces=np.asarray(D['faces']);out=[];sheet=Image.new('RGB',(1350,390),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((44,88)):
 q=cs[i];assert q['part']=='reserve'
 src=np.asarray(Image.open(R/f"{q['prefix']}-reserve{i}-private.jpg").convert('RGB').resize((900,360))).astype(float)/255
 a=np.asarray(Image.open(R/f'northern-proxy-roof-height-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 b=np.asarray(Image.open(R/f'northern-wide-contiguous-surface-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 # Project candidate mesh through *uncorrected* Blender camera for fixed ROI.
 v=(W-C[i])@np.array(q['cameraFrame']).T;xy=(np.asarray(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None])*.6
 mask=Image.new('L',(900,360));g=ImageDraw.Draw(mask)
 for f in faces:
  if np.min(v[f,2])>0:g.polygon([tuple(t) for t in xy[f]],fill=255)
 M=binary_dilation(np.array(mask)>0,iterations=2)
 yy,xx=np.meshgrid(np.arange(360)+.5,np.arange(900)+.5,indexing='ij');raw=np.stack([xx/.6,yy/.6],-1);A,t=transform(i);uv=(raw@A.T+t)*.6-.5
 shift=np.stack([map_coordinates(src[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest') for k in range(3)],-1)
 changed=np.mean(abs(a-b),-1)>.02
 o=dict(row=i,regionPixels=int(M.sum()),changedRegionPixels=int((changed&M).sum()))
 for name,region in [('projectedSurface',M),('fullFrame',np.ones_like(M))]:
  E0=float(np.mean(abs(a[region]-src[region])));E1=float(np.mean(abs(b[region]-src[region])));C0=float(np.mean(abs(a[region]-shift[region])));C1=float(np.mean(abs(b[region]-shift[region])))
  o[name]=dict(rawBefore=E0,rawAfter=E1,rawReduction=1-E1/E0,correctedBefore=C0,correctedAfter=C1,correctedReduction=1-C1/C0)
 out.append(o);print(o,flush=True)
 Y,X=np.where(M);bbox=(max(X.min()-5,0),max(Y.min()-8,0),min(X.max()+6,900),min(Y.max()+9,360))
 for k,(lab,im) in enumerate([('source (anchor corrected)',shift),('prior physical scene',a),('physical multiview surface',b)]):
  enc=Image.fromarray(np.uint8(np.clip(im*255,0,255)));sheet.paste(enc.crop(bbox).resize((450,170)),(k*450,j*195+20));draw.text((k*450+4,j*195+3),f'{i}: {lab}',fill='white')
sheet.save(R/'northern-wide-contiguous-surface-actual-reserves-private.jpg',quality=93);(R/'northern-wide-contiguous-surface-actual-metrics-private.json').write_text(json.dumps(out,indent=2))
