"""Re-rectify already attributed original CC Commons photographs at native detail.
No generative enhancement or held-out images used. Existing crop coordinates retained."""
import hashlib,urllib.parse,subprocess,json,numpy as np
from PIL import Image
from pathlib import Path
out=Path('quality-pilot-387/assets/native-facades');out.mkdir(parents=True,exist_ok=True)
src=[('HSBC_Building,_The_Bund,_Dec_2017.jpg','b4063ab57276e6b06039ed2607ae572ea987f9b65b5e0224b912191b94e0cf69'),('Shanghai_Customs_House_Dec_2017.jpg','0ca633652f38499bd4b7d8f476055dfbea2efe2a32ee53d126c3f595dd8715d9')]
sources=[]
for name,expected in src:
 h=hashlib.md5(name.encode()).hexdigest();url=f'https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{urllib.parse.quote(name)}';p=out/name
 if not p.exists():subprocess.run(['curl','-L','--retry','2','--max-time','60','-A','ShanghaiBundReconstruction/1.0 licensed image research','-fsS',url,'-o',str(p)],check=True)
 actual=hashlib.file_digest(open(p,'rb'),'sha256').hexdigest();assert actual==expected,(name,actual);sources.append({'source':url,'author':'ScareCriterion12','license':'CC BY-SA 4.0','licenseUrl':'https://creativecommons.org/licenses/by-sa/4.0/','sha256':actual,'size':Image.open(p).size})
def rectify(file,preview,quad,outsize,dest):
 im=Image.open(out/file).convert('RGB');sx=im.width/preview[0];sy=im.height/preview[1];quad=tuple(c for x,y in quad for c in (x*sx,y*sy));patch=im.transform(outsize,Image.Transform.QUAD,quad,resample=Image.Resampling.BICUBIC);rgb=np.asarray(patch,dtype=np.float32)*np.array([.94,.98,1.045]);result=Image.fromarray(np.uint8(np.clip(rgb,0,255)));p=out/dest;result.save(p,'WEBP',quality=97,method=6);return {'name':dest,'dimensions':outsize,'sha256':hashlib.file_digest(open(p,'rb'),'sha256').hexdigest(),'license':'CC BY-SA 4.0'}
r=[rectify(src[0][0],(960,543),[(103,226),(90,472),(876,472),(875,226)],(4096,1312),'hsbc-facade.webp'),
   rectify(src[0][0],(960,543),[(418,158),(414,224),(546,224),(542,158)],(768,552),'hsbc-crown.webp'),
   rectify(src[1][0],(500,889),[(32,358),(22,734),(481,734),(468,358)],(2816,2704),'customs-facade.webp')]
(out/'report.json').write_text(json.dumps({'sources':sources,'derivatives':r,'changes':'Native-resolution rectification using prior marked crop, mild color balance. Historic condition, source baked light/foreground obstructions remain.'},indent=2));print(r)
