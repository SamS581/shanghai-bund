"""Actual source-register old temporary activity vs day-local visibility.
Use geometry-derived projected cart bounding regions, not reference colors.
Same source camera and walking frames as 1365 baseline."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348';o=d/'day-activity-1370/actual-1371';b=d/'native-towers-1363/actual-1365';q=json.load(open(d/'native-towers-1363/south-held-02-pose-1363-private.json'));v=json.load(open(p/'vendor-template-560-private.json'));C=np.asarray(q['cameraWorldM']);R=np.asarray(q['rotationWorldToCamera']);W,H=1024,768;fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[W,H,W,H];mask=Image.new('L',(W,H));dr=ImageDraw.Draw(mask)
for name,prefix in [('red',('observed umbrella','photo-guided red cart')),('blue',('observed cart',))]:
 a=np.concatenate([np.asarray(z['bbox']) for k,z in v.items() if k.startswith(prefix)]);lo=a.min(0);hi=a.max(0)
 if name=='red':lo[0]=min(lo[0],29.25);hi[0]=max(hi[0],31.75);lo[1]=min(lo[1],-123.1);hi[1]=max(hi[1],-120.6);hi[2]=max(hi[2],.75)
 P=np.array([[x,z,-y] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]);a=(P-C)@R.T;uv=a[:,:2]/np.maximum(a[:,2,None],.01)*[fx,fy]+[cx,cy];lo=uv.min(0);hi=uv.max(0);dr.rectangle((lo[0],lo[1],hi[0],hi[1]),fill=255)
M=np.asarray(mask)>0;mask.save(o/'geometry-derived-vendor-mask-1371.png');ref=Image.open(d/'native-towers-1363/south-held-02-ref-private.png').convert('RGB');R0=np.asarray(ref,'f4')/255;ims=[Image.open(b/'held-02-base-oidn.png').convert('RGB'),Image.open(o/'held-02-vendorOff-oidn.png').convert('RGB')];A=[np.asarray(i,'f4')/255 for i in ims];a,c=[float(abs(z[M]-R0[M]).mean()) for z in A];rows=[{'case':'held-02','actual':True,'geometryFixedPixels':int(M.sum()),'baseMAE':a,'candidateMAE':c,'relativeImprovementPct':100*(1-c/max(a,1e-8))}]
proof=Image.new('RGB',(1500,780),'#222');dr=ImageDraw.Draw(proof)
for j,im in enumerate([ref]+ims):im.thumbnail((500,375));proof.paste(im,(j*500,0));dr.text((j*500+4,377),['independent actual photo','prior physical 2026 cart','2025 day-local visibility'][j],fill='white')
I=[Image.open(b/'walk-south-base-oidn.png').convert('RGB'),Image.open(o/'walk-south-vendorOff-oidn.png').convert('RGB')];a,c=[np.asarray(z,'f4')/255 for z in I];rows.append({'case':'walk-south','actual':True,'unmatchedNovelView':True,'meanFrameRGBChange':float(abs(a-c).mean())})
for j,im in enumerate(I):im.thumbnail((750,375));proof.paste(im,(j*750,390));dr.text((j*750+4,767),['prior actual walking day','local 2025 day activity candidate'][j],fill='white')
proof.save(o/'comparison-1371-private.jpg',quality=94);(o/'evaluation-1371-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual day source-conditioned local temporary activity test. Geometry-defined bounds, moving people source/reference not reconstructed. No permanent geometry removal.'},indent=2));print(rows,flush=True)
