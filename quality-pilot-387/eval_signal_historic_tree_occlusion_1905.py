"""Independent scene-wide and façade-region check for root-fixed local tree corrections."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import binary_erosion,binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-historic-occlusion-render-1905'
views=[(74,'upper',(600,0,1100,420)),(76,'upper',(600,0,1100,420)),(80,'upper',(600,0,1100,420)),(78,'broad',(465,125,1100,585)),(82,'broad',(465,125,1100,585))]
def arr(p):return np.asarray(p.convert('RGB'),np.float32)/255
R=[];mont=Image.new('RGB',(1500,5*375),'#222');d=ImageDraw.Draw(mont)
for k,(i,name,crop) in enumerate(views):
 p=Image.open(A/f'{i}-source-private.png').crop(crop);b=Image.open(O/f'{i}-{name}-baseline.png');c=Image.open(O/f'{i}-{name}-candidate.png');ref,B,C=map(arr,[p,b,c]);eb=np.abs(ref-B);ec=np.abs(ref-C);r,g,bl=ref.transpose(2,0,1);l=ref.mean(2);sat=ref.max(2)-ref.min(2)
 green=(g>r*.99)&(g>bl*1.15)&(l<.65);green=binary_erosion(green,iterations=2)
 # Fixed region includes the main historic roof and upper body, excluding tower on left.
 ys,xs=np.meshgrid(np.arange(crop[1],crop[3]),np.arange(crop[0],crop[2]),indexing='ij');roi=(xs>=800)&(ys>=155)&(ys<=390);stone=roi&(l>.27)&(l<.8)&(sat<.29)&~binary_dilation(green,iterations=3)&~((bl>r*1.14)&(bl>.57))
 q={'row':i,'crop':name,'wholeMAE':[float(eb.mean()),float(ec.mean())],'masonryMAE':[float(eb[stone].mean()),float(ec[stone].mean())],'greenMAE':[float(eb[green].mean()),float(ec[green].mean())],'greenPixels':int(green.sum()),'masonryPixels':int(stone.sum())}
 for key in ['whole','masonry','green']:q[key+'ImprovementPct']=100*(1-q[key+'MAE'][1]/q[key+'MAE'][0])
 R.append(q);print(i,{key:round(q[key+'ImprovementPct'],2)for key in ['whole','masonry','green']},flush=True)
 for j,(lab,im) in enumerate([('Independent photo',p),('Before',b),('Candidate',c)]):
  im=im.copy();im.thumbnail((500,350));d.text((j*500+5,k*375+3),f'{i} | {lab}',fill='white');mont.paste(im,(j*500,k*375+23))
(O/'tree-eval-public.json').write_text(json.dumps({'limits':'Approximate color masks are evaluation only. Scene-wide crops plus visible masonry and green pixel errors; no photorealism claim.','results':R},indent=2));mont.save(O/'comparison-private.jpg',quality=91)
