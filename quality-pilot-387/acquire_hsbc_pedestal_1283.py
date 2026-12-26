"""Reacquire the previously licensed Suicasmo CC0 native HSBC day photo
for fixed lower pedestal surface appearance, after workspace recovery.
Verify Commons license and exact original SHA1. Rectify previously recorded
face quad, not a new heldout fit."""
from pathlib import Path
import json,urllib.request,urllib.parse,hashlib,cv2,numpy as np
from PIL import Image
p=Path('quality-pilot-387/hsbc-pedestal-1283');p.mkdir(exist_ok=True)
title='File:HSBC Building, Shanghai 20250501-1.jpg';params={'action':'query','format':'json','formatversion':'2','prop':'imageinfo','iiprop':'url|size|sha1|extmetadata','titles':title}
headers={'User-Agent':'Bund-physical-reconstruction-research/1.0 (licensed media inspection)'}
def get(u):return urllib.request.urlopen(urllib.request.Request(u,headers=headers),timeout=55).read()
r=json.loads(get('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(params)))['query']['pages'][0]['imageinfo'][0];lic=r['extmetadata']['LicenseShortName']['value'];assert 'CC0' in lic,lic;src=p/'original-2025.jpg';b=get(r['url']);assert len(b)==r['size'] and hashlib.sha1(b).hexdigest()==r['sha1'];src.write_bytes(b)
im=Image.open(src).convert('RGB');W,H=768,480;quad=np.asarray([[823,293],[678,308],[669,401],[823,392]],'f4')*(im.width/1500);T=cv2.getPerspectiveTransform(quad,np.asarray([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4'));arr=cv2.warpPerspective(np.array(im),T,(W,H));Image.fromarray(arr).save(p/'fixed-pedestal-2025-day.png')
# Robust source-appearance normalization; keep window relief, not direct
# sunny illumination. No synthetic night color projected into geometry.
a=arr.astype('f4')/255;v=a.mean(-1);stone=(v>.37)&(a.max(-1)-a.min(-1)<.25);gray=v/(max(float(np.median(v[stone])),.1));chroma=np.array([.67,.64,.59]);rgb=np.clip(gray[...,None]*chroma,0,1);Image.fromarray(np.uint8(rgb*255+.5)).save(p/'pedestal-estimated-diffuse.png');rep={'source':r['descriptionurl'],'license':lic,'credit':'Suicasmo','originalSHA1':r['sha1'],'originalSize':[im.width,im.height],'fixedKnownQuadAt1500Px':[[823,293],[678,308],[669,401],[823,392]],'limits':'Previously calibrated day face, estimated neutral limestone diffuse normalization. Night illumination remains separate and inferred. No new whole-photo reserve fit.'};(p/'source-1283-public.json').write_text(json.dumps(rep,indent=2));print(rep)
