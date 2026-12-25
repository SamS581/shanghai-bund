"""Make native source tower-only crops for fixed projection onto measured
physical geometry. Polygons from training images only; exclude skyline,
occluded lower facade, neighboring buildings and crown wires. Source
material retains dusk illumination; not intrinsic albedo."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387/bund-center-871');M={q['key']:q for q in json.load(open(p/'manifest-private.json'))};P={
 175:[(339,390),(425,390),(434,447),(443,451),(447,459),(457,488),(462,711),(309,711),(304,492),(309,486),(320,476),(323,455),(336,451)],
 199:[(336,394),(425,396),(430,421),(432,456),(442,461),(452,462),(461,499),(466,699),(433,713),(405,705),(402,685),(363,650),(332,633),(301,628),(305,490),(315,480),(319,459),(334,456)],
 245:[(325,390),(417,392),(421,427),(426,458),(435,461),(444,468),(448,503),(451,650),(423,698),(420,717),(399,723),(364,706),(333,696),(285,696),(287,496),(292,487),(301,470),(319,458)]}
rows=[]
for k,pts in P.items():
 q=M[k];im=Image.open(p/f'crown-{k}.jpg').convert('RGB');mask=Image.new('L',im.size);ImageDraw.Draw(mask).polygon(pts,fill=255);m=binary_erosion(np.asarray(mask)>0,iterations=3);rgba=np.dstack([np.asarray(im),m.astype('u1')*255]);Image.fromarray(rgba).save(p/f'body-{k}-884-rgba.png')
 rows.append(q|{'maskPixels':int(m.sum()),'file':f'body-{k}-884-rgba.png'})
(p/'body-884-private.json').write_text(json.dumps(rows,indent=2))
rep={'trainingViews':list(P),'maskPixels':[q['maskPixels'] for q in rows],'limits':'Manual actual native source body-only masks, excludes top crown wires/occluded lower sections and adjacent buildings. Fixed physical mesh projection; daytime/nighttime separate materials, independent validation required.'};(p/'body-884-public.json').write_text(json.dumps(rep,indent=2));print(rep)
