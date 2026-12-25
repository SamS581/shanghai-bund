"""Recover the exact three training camera poses and six 463 perspective
matrices from indexed shader constants. Project their original full-panorama
semantic labels into each exact source image. Explicitly omit near people,
lamps, vegetation, water and sky from BUILDING material projector, maintaining
old RGB and geometric visibility gates. No held-out photos read."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
p=Path(__file__).resolve().parent/'north-context-1016'/'active-projector-1090';d=p/'semantic-clean-1098';d.mkdir(exist_ok=True);G=json.load(open(p/'indexed-graph-1092-private.json'))['nodes'];P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];rows=[];proof=Image.new('RGB',(1536,1260),'#222');draw=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16);cv2.setNumThreads(1)
def val(node,index):return node['inputs'][index]['default']
for j,n in enumerate(G):
 name=n.get('image','');
 if not name.startswith('north-city-') or '-depth' in name or '-id' in name:continue
 i=int(name.split('-')[2].split('.')[0]);src=np.asarray(Image.open(p/(name+'-private.bin')).convert('RGBA'));H,W=src.shape[:2];C=np.asarray(val(G[j-13],1))[[0,2,1]]*[1,1,-1];R=np.asarray([val(G[j-12],1),val(G[j-11],1),val(G[j-10],1)])[:,[0,2,1]]*[1,1,-1];scale=float(val(G[j-7],1));pose=min(P,key=lambda q:np.linalg.norm(np.array(q['cameraLocalM'])-C));err=np.linalg.norm(np.array(pose['cameraLocalM'])-C);assert err<.0001,err
 yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/(W*scale),(yy+.5-H/2)/(H*scale),np.ones_like(xx)],-1)@R;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);rays=rays@np.asarray(pose['rotationCameraToWorld']);u=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi;lab=np.asarray(Image.open(Path('capture/train')/(pose['id']+'-labels.png')));lh,lw=lab.shape;sem=lab[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw]
 # Verify orientation against source photo colors, not just position.
 rgb=np.asarray(Image.open(Path('capture/train')/(pose['id']+'-rgb.webp')).convert('RGB'));rh,rw=rgb.shape[:2];ref=cv2.remap(rgb,(u*rw-.5).astype('f4'),(v*rh-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);valid=src[...,3]>250;rgbMAE=float(np.mean(np.abs(src[valid,:3].astype('f4')-ref[valid].astype('f4'))/255));assert rgbMAE<.14,(i,rgbMAE)
 # Strict building semantic gating with a 1.5 source-pixel edge feather.
 # No vegetation, people, water, sky, lamps or unknown label allowed.
 building=sem==2;distance=cv2.distanceTransform(building.astype('u1'),cv2.DIST_L2,3);a=np.clip(distance/2.2,0,1);out=src.copy();out[...,3]=np.uint8(src[...,3]*a);assert np.array_equal(src[...,:3],out[...,:3]);Image.fromarray(out,'RGBA').save(d/f'north-city-{i}-1098-rgba-private.png',compress_level=6)
 old=src[...,3]>0;hist={int(k):int(v) for k,v in zip(*np.unique(sem[old],return_counts=True))};rows.append({'sourceIndex':i,'trainingCameraStationM':float(C[2]),'exactPoseDistanceM':float(err),'nativeSourceReprojectionMeanRGBError':rgbMAE,'sourceAlphaPixels':int(old.sum()),'retainedBuildingAlphaPixels':int((out[...,3]>0).sum()),'originalSemanticCounts':hist});print(rows[-1],flush=True)
 for k,arr in enumerate([src,out]):
  crop=Image.fromarray(arr,'RGBA').crop((0,550,1536,900)).resize((768,175));bg=Image.new('RGBA',crop.size,(35,35,35,255));bg.alpha_composite(crop);proof.paste(bg.convert('RGB'),(k*768,i*210));draw.text((k*768+4,i*210+180),f'source {i} | '+['original active','exact source semantic gate'][k],font=font,fill='white')
proof.save(d/'proof-1098-private.jpg',quality=94);(d/'report-1098-public.json').write_text(json.dumps({'rows':rows,'limits':'Exact original shader source camera geometry verified against source image colors. Training semantic segmentation imperfect, retained RGB unchanged, non-building alpha suppressed. Actual comparison still required.'},indent=2));print('1098 complete',len(rows),flush=True)
