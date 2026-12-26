"""Photo-supported physical morphology prior for two mapped Hyatt towers.
Public historic photography and official hotel floor count; actual 2025
night window occupancy is not measured."""
import numpy as np,json
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/north-night-context-1158');q=Path('quality-pilot-387/north-context-1016/joint-bank-1091/geometry-1091-private.json');G=json.load(open(q))
# normalized source rectangles manually chosen inside glass/stone and
# windows, not sky or trees. Sample full-resolution original image.
samples=[(1,'stone',(487/800,265/930,519/800,490/930)),(1,'glass',(351/800,174/930,472/800,203/930)),(1,'window',(445/800,269/930,468/800,400/930)),(0,'blue_hour_glass',(154/717,202/1000,218/717,365/1000)),(0,'blue_hour_rooms',(112/717,204/1000,230/717,350/1000))]
rows={}
for i,key,rect in samples:
 im=Image.open(p/f'context-original-{i:02}.jpg').convert('RGB');W,H=im.size;box=tuple(round(a*b) for a,b in zip(rect,(W,H,W,H)));a=np.array(im.crop(box),dtype='f4')/255;rgb=a.reshape(-1,3);L=rgb@np.array([.2126,.7152,.0722]);rows[key]={'sourceIndex':i,'sourceNormalizedRect':rect,'medianRGB':np.median(rgb,axis=0).tolist(),'darkRGB':np.median(rgb[L<=np.quantile(L,.22)],axis=0).tolist(),'lightRGB':np.median(rgb[L>=np.quantile(L,.78)],axis=0).tolist(),'samples':len(rgb)}
rep={'hotelSources':['https://newsroom.hyatt.com/2008-02-01-Hyatt-Hotels-Resorts-Celebrates-China-s-New-Year-With-Hotel-Openings-In-Shanghai-Beijing-And-Beyond','https://www.hyatt.com/grand-hyatt/en-US/shang-hyatt-on-the-bund-shanghai','https://commons.wikimedia.org/wiki/File:Hyattonthebund20071220161043.jpg','https://commons.wikimedia.org/wiki/File:Hyatt_on_the_Bund_hotel,_Shanghai.jpg'],'floors':33,'towerIds':[98,99],'podiumId':80,'candidateTopsM':[float(np.array(G[str(i)]['V'])[:,1].max()) for i in (98,99)],'candidatePodiumTopM':float(np.array(G['80']['V'])[:,1].max()),'samples':rows,'limits':'Photo appearance palette and observable facade morphology from historic licensed photographs; photometric albedo and exact side orientation/lighting are inferred. Shape from existing 1084 held-out roof fit, podium from 1091. No recent night occupancy claim.'}
(p/'hyatt-morphology-1169-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
