"""Only visible dark Union Friendship Tower surfaces, excluding Waldorf,
roof foreground and vegetation. Fixed native training crops."""
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1);d=Path('quality-pilot-387/south-context-tower-914');M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
polys={199:[(288,202),(353,180),(354,150),(430,130),(497,151),(498,181),(559,198),(557,231),(533,253),(485,268),(444,305),(444,468),(386,470),(329,453),(289,423)],220:[(252,185),(330,161),(330,130),(411,116),(484,148),(484,174),(544,189),(542,224),(518,250),(463,271),(432,300),(427,453),(373,464),(320,430),(253,402)],244:[(216,178),(291,150),(291,123),(385,99),(455,124),(456,151),(527,177),(525,219),(491,235),(452,255),(399,277),(389,393),(344,420),(294,388),(216,350)],260:[(191,148),(266,127),(268,107),(371,87),(439,117),(441,143),(496,164),(490,195),(445,215),(405,238),(386,260),(380,386),(319,395),(267,375),(192,343)]}
rows=[]
for k,poly in polys.items():
 im=Image.open(d/f'view-{k}.jpg').convert('RGB');A=Image.new('L',im.size);ImageDraw.Draw(A).polygon(poly,fill=255);a=cv2.erode(np.asarray(A).copy(),np.ones((5,5),'u1'));alpha=(np.clip(cv2.distanceTransform((a>0).astype('u1'),cv2.DIST_L2,3)/5,0,1)*255).astype('u1');im.putalpha(Image.fromarray(alpha));name=f'union-{k}-native-920-rgba.png';im.save(d/name);rows.append({**M[k],'file':name,'maskPixels':int((alpha>0).sum())})
(d/'union-native-920-private.json').write_text(json.dumps(rows,indent=2));print([(r['key'],r['maskPixels']) for r in rows])
