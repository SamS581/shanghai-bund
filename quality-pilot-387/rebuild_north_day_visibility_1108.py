"""Rebuild exact daytime 472 depth/identity for corrected joint geometry.
Public training source alpha originally conservative. Preserve original RGB
and unaffected old geometry cache, patch only change region. Independent
whole-photo holdouts not read. Use original calibrated full pinhole, including
small principal-point shift and differing normalized focal dimensions."""
import json,numpy as np,struct,subprocess,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'joint-bank-1091';source=p/'active-day-1104';out=source/'joint-day-1108';out.mkdir(exist_ok=True);G=json.load(open(p/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));I=json.load(open(d/'actual-pass-indices-1100-private.json'));nodes=json.load(open(source/'indexed-graph-1104-private.json'))['nodes'];changed=set(map(int,C));tri=[];cameras=[];ids=np.array([I.get(x['object'],0) for x in G],'i4');changedPass=ids[list(changed)];assert np.all(changedPass>0)
for id,o in enumerate(G):
 z=C.get(str(id),o);v=np.asarray(z['V'],'f4')
 for face in z['F']:
  for j in range(1,len(face)-1):tri.append((v[face[0]],v[face[j]],v[face[j+1]],id))
for j,n in enumerate(nodes):
 name=n.get('image','')
 if not name.startswith('north-day-') or '-depth' in name or '-id' in name:continue
 val=lambda q:q['inputs'][1]['default'];O=(np.asarray(val(nodes[j-13]),'f4')[[0,2,1]]*[1,1,-1]).astype('f4');R=(np.asarray([val(nodes[j-k]) for k in (12,11,10)],'f4')[:,[0,2,1]]*[1,1,-1]).astype('f4');K=np.array([val(nodes[j-7]),val(nodes[j-4]),val(nodes[j-6]),val(nodes[j-3])]);k=int(name.split('-')[2].split('.')[0]);W,H=Image.open(source/f'north-day-{k}-depth.png-private.bin').size;cameras.append({'k':k,'C':O,'R':R,'K':K,'W':W,'H':H})
assert len(cameras)==6
ip=out/'raster.in';op=out/'raster.out'
with open(ip,'wb') as f:
 f.write(struct.pack('ii',len(tri),len(cameras)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in cameras:f.write(q['C'].tobytes()+q['R'].tobytes()+struct.pack('iiffff',q['W'],q['H'],*(q['K']*[q['W'],q['H'],q['W'],q['H']])))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True);rows=[];qdata=[]
with open(op,'rb') as f:
 for q in cameras:
  k=q['k'];W,H=q['W'],q['H'];fx,fy,cx,cy=q['K']*[W,H,W,H];j=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);yy,xx=np.mgrid[:H,:W];factor=np.sqrt(1+((xx+.5-cx)/fx)**2+((yy+.5-cy)/fy)**2);newDist=z*factor;valid=(j>=0)&(z<1e10);newId=np.where(valid,ids[np.maximum(j,0)],0);a=np.asarray(Image.open(source/f'north-day-{k}-depth.png-private.bin').convert('RGB')).copy();b=np.asarray(Image.open(source/f'north-day-{k}-id.png-private.bin').convert('RGB')).copy();oldD=(a[...,0].astype('i4')*256+a[...,1])*3500/65535;oldId=b[...,0].astype('i4')*256+b[...,1];oldAffected=np.isin(oldId,changedPass);newAffected=np.isin(j,list(changed));replace=oldAffected|(newAffected&((newDist<oldD+2)|(oldId==0)));dep=np.uint16(np.clip(np.where(valid,np.round(newDist/3500*65535),0),0,65535));a[...,0]=np.where(replace,dep>>8,a[...,0]);a[...,1]=np.where(replace,dep&255,a[...,1]);b[...,0]=np.where(replace,newId>>8,b[...,0]);b[...,1]=np.where(replace,newId&255,b[...,1]);Image.fromarray(a).save(out/f'north-day-{k}-1108-depth.png');Image.fromarray(b).save(out/f'north-day-{k}-1108-id.png');q['newId']=b[...,0].astype('i4')*256+b[...,1];q['newD']=(a[...,0].astype('i4')*256+a[...,1])*3500/65535;q['j']=j;q['Z']=z
  rgb=np.asarray(Image.open(source/f'north-day-{k}.png-private.bin').convert('RGBA'));HH,WW=rgb.shape[:2];oldAlpha=rgb[...,3]>127;idN=cv2.resize(q['newId'].astype('f4'),(WW,HH),interpolation=cv2.INTER_NEAREST).astype('i4');vis=(idN>0);# original manual sky/foreground mask stays; identify remaining source support with exact geometry
  keep=oldAlpha&vis;im=rgb.copy();# preserve retained colors exactly, suppress invalid ID contribution via alpha for smoother edge
  im[...,3]=np.where(vis,rgb[...,3],0);Image.fromarray(im).save(out/f'north-day-{k}-1108-rgba-private.png');q['rgb']=rgb;q['idNative']=idN;q['keep']=keep;qdata.append(q);rows.append({'sourceIndex':k,'sourceDepthPatches':int(replace.sum()),'oldChangedPixels':int(oldAffected.sum()),'newChangedPixels':int(newAffected.sum()),'originalAlphaPixels':int(oldAlpha.sum()),'newIdQualifiedAlphaPixels':int(keep.sum()),'untouchedOldDepthIdBytesPreserved':True})
# Object day material palette based solely on actual source alpha plus valid
# corrected modeled object ID. Colors are daytime appearance, not measured albedo.
P=[]
for i,name in enumerate(G):
 ID=ids[i]
 if ID<=0 or not name['object'].startswith('solid north context'):continue
 colors=[];views=0
 for q in qdata:
  m=q['keep']&(q['idNative']==ID);n=int(m.sum())
  if n>=15:colors.append(q['rgb'][m,:3][::max(1,n//400)]);views+=1
 if not colors:continue
 a=np.concatenate(colors);med=np.median(a,0)/255.;P.append({'objectId':i,'object':name['object'],'views':views,'sampleCount':len(a),'medianDayRGB':med.tolist(),'p20RGB':(np.percentile(a,20,0)/255).tolist(),'p80RGB':(np.percentile(a,80,0)/255).tolist()})
(out/'report-1108-public.json').write_text(json.dumps({'rows':rows,'dayPaletteObjects':len(P),'palette':P,'limits':'Public training photographs from two nearby stations, low pixel density and no full daylight coverage. Exact corrected subset modeled source visibility, unchanged original RGB, no holdout training. Palette is observed appearance not measured diffuse albedo. Actual render required.'},indent=2));print(rows,'palette',len(P),flush=True)
