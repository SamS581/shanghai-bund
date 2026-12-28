"""Independent actual views: fixed blue roof source regions, visual and mean
RGB comparison. The appearance mask is a source-only predefined diagnostic;
not a claim of exact surveyed structure or a route."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=json.load(open(R/'south-dock-canopy-wide-roof-polygons-private.json'));out=[];sheet=Image.new('RGB',(960,440),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((86,88)):
 im=Image.open(R/f'southern-canopy-wide-source-reserve{i}-private.jpg').convert('RGB');P=Image.new('L',im.size);d=ImageDraw.Draw(P)
 for points in S[str(i)].values():d.polygon([tuple(v)for v in points],fill=255)
 src=im.resize((1120,680)).crop((220,270,830,440));M=np.asarray(P.resize((1120,680),Image.Resampling.NEAREST).crop((220,270,830,440)))>0;a=Image.open(R/f'southern-canopy-visual-{i}-prior-private.png').convert('RGB');b=Image.open(R/f'southern-canopy-visual-{i}-candidate-private.png').convert('RGB');assert src.size==a.size==b.size
 v=np.asarray(src).astype(float)/255;M&=((v[...,2]-v[...,0])>.075)&((v[...,1]-v[...,0])>.027)&(v[...,2]>.37);A=np.asarray(a).astype(float)/255;B=np.asarray(b).astype(float)/255;assert M.sum()>1200
 e0=float(np.mean(abs(A[M]-v[M])));e1=float(np.mean(abs(B[M]-v[M])));o=dict(row=i,priorError=e0,candidateError=e1,reduction=1-e1/e0,pixels=int(M.sum()));out.append(o);print(o,flush=True)
 for k,(lab,img) in enumerate([('source',src),('prior',a),('physical canopy candidate',b)]):sheet.paste(img.resize((320,190)),(k*320,j*220+20));draw.text((k*320+4,j*220+4),str(i)+' '+lab,fill='white')
sheet.save(R/'southern-canopy-visual-reserve-comparison-private.jpg',quality=94);(R/'southern-canopy-visual-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
