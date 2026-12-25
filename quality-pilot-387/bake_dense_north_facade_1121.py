"""Camera-balanced, robustly corroborated dense northern facade appearance.
Use existing 43 corrected metric face quads plus 25 more original training
views; choose one stable primary native source per facade and alternate only
at gaps. Three independently spaced views anchored to chosen source color
required, retain observed prior where dense evidence unavailable. No holdouts,
no invented texture or new geometry. Output experimental fixed atlas."""
import json,numpy as np,cv2,sys
from north_multiview_gate_1121 import valid_source_taps, choose_qualified_source
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');s=p/'north-context-1016';d=s/'joint-bank-1091';src=d/'native-projector-1101';dense=d/'dense-training-1117';prior=d/'facade-atlas-1105';out=d/'facade-atlas-1121';out.mkdir(exist_ok=True);cv2.setNumThreads(1)
old=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='train'];V=old+json.load(open(dense/'views-1117-private.json'));H,W=V[0]['shape'];F=V[0]['F']
for i,q in enumerate(V):
 if i<len(old):f=src/(q['name']+'-1101-rgba-private.png');vf=src/(q['name']+'-1101-visibility-private.npz')
 else:f=dense/(q['name']+'-rgba-private.png');vf=dense/(q['name']+'-visibility-private.npz')
 a=np.asarray(Image.open(f).convert('RGBA'),'u1');q['rgb']=a[...,:3].copy();q['a']=a[...,3].copy();D=np.load(vf);q['id']=D['ids'];q['radial']=D['radial'].astype('f4');q['C']=np.asarray(q['C'],'f4');q['R']=np.asarray(q['R'],'f4')
G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));faces=json.load(open(prior/'report-1105-private.json'))['faces'];rows=[];proof=Image.new('RGB',(960,((len(faces)+2)//3)*205),'#222');dr=ImageDraw.Draw(proof)
for j,face in enumerate(faces):
 i=face['objectId'];P=np.asarray(face['cornersWorld'],'f4');L,h=face['sizeM'];Ht,Wt=face['shape'];cent=np.asarray(C.get(str(i),G[i])['V']).mean(0);N=np.cross(P[1]-P[0],P[3]-P[0]);N/=np.linalg.norm(N);N*=1 if np.dot(P.mean(0)-cent,N)>0 else -1
 u,v=np.meshgrid((np.arange(Wt)+.5)/Wt,(np.arange(Ht)+.5)/Ht);pos=(1-v[...,None])*(P[0]+u[...,None]*(P[1]-P[0]))+v[...,None]*(P[3]+u[...,None]*(P[2]-P[3]));colors=[];weights=[];visible=[]
 for q in V:
  r=(pos-q['C'])@q['R'].T;z=r[...,2];uv=r[...,:2]/np.maximum(z[...,None],.001)*F+[W/2,H/2];xx=np.clip(np.rint(uv[...,0]-.5),0,W-1).astype('i4');yy=np.clip(np.rint(uv[...,1]-.5),0,H-1).astype('i4');inside=(z>100)&(uv[...,0]>=.5)&(uv[...,0]<W-.5)&(uv[...,1]>=.5)&(uv[...,1]<H-.5);dist=np.linalg.norm(r,axis=-1);facing=np.sum((q['C']-pos)*N,axis=-1)/np.maximum(dist,.001);geom=inside&(facing>.2)&(q['id'][yy,xx]==i)&(np.abs(q['radial'][yy,xx]-dist)<np.maximum(3,.008*dist));alpha=cv2.remap(q['a'],uv[...,0].astype('f4')-.5,uv[...,1].astype('f4')-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255.;tapOK=valid_source_taps(uv,q['id'],q['radial'],q['a'],i,dist);valid=geom&tapOK&(alpha>.53);rgb=cv2.remap(q['rgb'],uv[...,0].astype('f4')-.5,uv[...,1].astype('f4')-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255.;colors.append(rgb);weights.append(np.where(valid,alpha*np.maximum(facing,.1)/(np.maximum(dist/600,.1)**1.4),0).astype('f4'));visible.append(geom)
 A=np.stack(colors);w=np.stack(weights);M=w>0;geom=np.stack(visible).any(0)
 # Camera independence is now evaluated on actual color-agreeing samples,
 # with the chosen photo bracketed by two cameras each >=5m away.
 idx,rgb,keep,n,primary=choose_qualified_source(A,w,[float(q['C'][2]) for q in V]);keep&=geom
 oldBytes=np.asarray(Image.open(prior/face['texture']).convert('RGBA'))[::-1].copy();oldTex=oldBytes.astype('f4')/255.;assert oldTex.shape[:2]==(Ht,Wt)
 # Direct evidence replaces old only when independent dense observations
 # qualify. Preserve older observed and estimated material alpha elsewhere.
 feather=np.minimum(cv2.distanceTransform(keep.astype('u1'),cv2.DIST_L2,3)/1.8,1.)
 alpha=np.where(keep,np.maximum(feather,.82),0);newA=np.maximum(oldTex[...,3],alpha);outRGB=np.where(keep[...,None],rgb,oldTex[...,:3]);result=oldBytes.copy();result[keep,:3]=np.rint(np.clip(rgb[keep]*255,0,255)).astype('u1');result[keep,3]=np.maximum(oldBytes[keep,3],np.rint(alpha[keep]*255).astype('u1'));assert np.array_equal(result[~keep],oldBytes[~keep]);name=f'{i:03d}-face-{face["face"]}-1121-rgba-private.png';Image.fromarray(result[::-1].copy()).save(out/name)
 newdict=dict(face);newdict.update({'texture':name,'denseQualifiedTexels':int(keep.sum()),'densePreviouslyLowAlphaTexels':int((keep&(oldTex[...,3]<.55)).sum()),'denseMedianViews':float(np.median(n[keep])) if keep.any() else 0,'densePrimaryTraining':V[primary]['name'],'denseMeanAbsChange':float(np.mean(np.abs(outRGB-oldTex[...,:3])[keep])) if keep.any() else 0});rows.append(newdict);print(i,face['face'],int(keep.sum()),newdict['densePreviouslyLowAlphaTexels'],flush=True)
 # Diagnostic proof of existing vs augmented surface, not scene render.
 a=Image.fromarray(np.uint8(np.clip(oldTex[::-1,:,:3]*255,0,255)));b=Image.fromarray(np.uint8(np.clip(outRGB[::-1]*255,0,255)));a.thumbnail((156,176));b.thumbnail((156,176));x=(j%3)*320;y=(j//3)*205;proof.paste(a,(x,y));proof.paste(b,(x+160,y));dr.text((x+2,y+180),f'{i}:{face["face"]} new {int((keep&(oldTex[...,3]<.55)).sum())}',fill='white')
summary={'faces':rows,'trainingViews':len(V),'qualifiedFaces':len(rows),'denseQualifiedTexels':sum(q['denseQualifiedTexels'] for q in rows),'densePreviouslyLowAlphaTexels':sum(q['densePreviouslyLowAlphaTexels'] for q in rows),'limits':'Chosen actual training source bracketed by two color-matching cameras each >=5m away; all four source sampling taps verify same depth/object/alpha. Prior RGBA bytes preserved outside qualification. Real source RGB fixed per face, no inferred geometry or additional material fill beyond prior. Low-alpha areas newly supported by direct photos. Not an actual render or claim of superresolution.'};(out/'report-1121-private.json').write_text(json.dumps(summary,indent=2));(out/'report-1121-public.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='faces'},indent=2));proof.save(out/'proof-1121-private.jpg',quality=94);print({k:v for k,v in summary.items() if k!='faces'},flush=True)
