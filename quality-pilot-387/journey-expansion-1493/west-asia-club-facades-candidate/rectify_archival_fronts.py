"""Licensed archival frontal appearance candidate. Separate from 2026
stereo-supported source. No non-private raw image publication. Asia
adaptation remains CC BY-SA 4.0; Club image CC0. No photometric albedo claim.
"""
import cv2,numpy as np,json,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent;cv2.setNumThreads(1)
d=json.load(open(O/'facades-public.json'))
sources=[
 {'way':'178410323','edge':2,'file':'asia-2021-cc-by-sa-original-private.jpg','native':[4581,3267],'preview':[1050,749],
  'url':'https://commons.wikimedia.org/wiki/File:亚细亚大楼正立面2021_(1).jpg','downloadUrl':'https://upload.wikimedia.org/wikipedia/commons/a/a4/%E4%BA%9A%E7%BB%86%E4%BA%9A%E5%A4%A7%E6%A5%BC%E6%AD%A3%E7%AB%8B%E9%9D%A22021_%281%29.jpg',
  'license':'CC BY-SA 4.0','licenseUrl':'https://creativecommons.org/licenses/by-sa/4.0/','author':'ScareCriterion12','taken':'2021-06-18','cornersPreview':[[200,225],[831,225],[831,705],[201,705]],
  'excludedPreviewPolygons':[[[189,384],[205,384],[209,712],[185,712]],[[191,624],[253,624],[253,647],[191,647]],[[194,675],[838,675],[838,716],[194,716]]]},
 {'way':'178410325','edge':4,'file':'club-2025-cc0-original-private.jpg','native':[6767,5449],'preview':[1050,845],
  'url':'https://commons.wikimedia.org/wiki/File:上海总会旧址2025.3.jpg','downloadUrl':'https://upload.wikimedia.org/wikipedia/commons/2/29/%E4%B8%8A%E6%B5%B7%E6%80%BB%E4%BC%9A%E6%97%A7%E5%9D%802025.3.jpg',
  'license':'CC0 1.0','licenseUrl':'https://creativecommons.org/publicdomain/zero/1.0/','author':'ScareCriterion12','taken':'2025-03-09','cornersPreview':[[183,279],[868,280],[867,710],[183,711]],
  'excludedPreviewPolygons':[[[804,423],[821,416],[822,714],[803,714]],[[813,433],[851,381],[868,381],[866,407],[822,447]],[[182,707],[873,706],[873,720],[182,720]]]}]
rows=[]
for s in sources:
 p=O/s['file'];im=cv2.imread(str(p));h,w=im.shape[:2];assert [w,h]==s['native']
 expected=s['native'];sx=w/s['preview'][0];sy=h/s['preview'][1];fr=next(q for q in d['faces']if q['way']==s['way']and q['edge']==s['edge']);L=np.linalg.norm(np.array(fr['endXZ'])-fr['startXZ']);Y=fr['topY']-fr['bottomY'];NW=2048;NH=int(round(NW*Y/L))
 pts=np.array(s['cornersPreview'],'f4')*[sx,sy];dest=np.array([[0,0],[NW-1,0],[NW-1,NH-1],[0,NH-1]],'f4');H=cv2.getPerspectiveTransform(pts.astype('f4'),dest)
 rgb=cv2.warpPerspective(im,H,(NW,NH),flags=cv2.INTER_LANCZOS4)
 mask=np.full((h,w),255,'u1')
 for pol in s['excludedPreviewPolygons']:
  cv2.fillPoly(mask,[np.round(np.array(pol)*[sx,sy]).astype('i4')],0)
 alpha=cv2.warpPerspective(mask,H,(NW,NH),flags=cv2.INTER_NEAREST);alpha=cv2.erode(alpha,np.ones((3,3),'u1'))
 day=np.dstack([rgb,alpha]);day[alpha==0,:3]=0
 # Conservative robust dusk tone match on measured overlapping stone-only texels.
 obs=cv2.imread(str(O/fr['atlas']),cv2.IMREAD_UNCHANGED)
 oh,ow=obs.shape[:2];small=cv2.resize(day,(ow,oh),interpolation=cv2.INTER_AREA).astype('f4')/255;truth=obs.astype('f4')/255
 lum=truth[...,:3].mean(-1);l0=small[...,:3].mean(-1);sat=truth[...,:3].max(-1)-truth[...,:3].min(-1);s0=small[...,:3].max(-1)-small[...,:3].min(-1)
 stable=(truth[...,3]>.99)&(small[...,3]>.98)&(lum>.36)&(lum<.85)&(l0>.36)&(l0<.85)&(sat<.20)&(s0<.2)
 gain=np.median(truth[stable,:3]/np.maximum(small[stable,:3],1e-6),axis=0)if stable.sum()>100 else np.array([.7,.7,.7])
 gain=np.clip(gain,.72,1.20)
 dusk=day.copy();dusk[...,:3]=np.clip(day[...,:3].astype('f4')*gain,0,255).astype('u1');dusk[alpha==0,:3]=0
 name=f'{s["way"]}-archival-day-private.png';name2=f'{s["way"]}-archival-dusk-tone-private.png'
 cv2.imwrite(str(O/name),day);cv2.imwrite(str(O/name2),dusk)
 # Separate 2026 support retained in a composite with archival candidates only in explicitly unobserved cells.
 actual=cv2.resize(obs,(NW,NH),interpolation=cv2.INTER_LINEAR).astype('f4')
 # Preserve all source support in separate base files; blend only near alpha edges to avoid holes.
 wt=actual[...,3:4]/255.;comp=np.empty_like(dusk);comp[...,:3]=np.round(actual[...,:3]*wt+dusk[...,:3]*(1-wt)).astype('u1')
 comp[...,3]=np.maximum(actual[...,3].astype('u1'),alpha);comp[comp[...,3]==0,:3]=0
 namec=f'{s["way"]}-dusk-observed-plus-archival-candidate-private.png';cv2.imwrite(str(O/namec),comp)
 ov=(truth[...,3]>.99)&(small[...,3]>.98);err0=np.mean(abs(truth[...,:3]-small[...,:3]),axis=-1);err1=np.mean(abs(truth[...,:3]-np.minimum(small[...,:3]*gain,1)),axis=-1)
 rows.append({**s,'rawBytes':p.stat().st_size,'rawSHA256':hashlib.sha256(p.read_bytes()).hexdigest(),'rawSHA1':hashlib.sha1(p.read_bytes()).hexdigest(),
  'rectification':'manual four-corner single-photo planar warp, not survey calibration','outputPixels':[NW,NH],'dayAtlas':name,'duskToneCandidateAtlas':name2,'observedDuskPlusArchivalCandidate':namec,'archivalEligiblePixels':int((alpha>0).sum()),'eligibleWallVisualAreaM2':float((alpha>0).mean()*L*Y),
  'sourceColorToneFitOverlapTexels':int(stable.sum()),'observedOverlapTexels':int(ov.sum()),'duskGainRGB':list(map(float,gain[::-1])),'overlapRGBMAEOriginal':float(err0[ov].mean())if ov.any() else None,'overlapRGBMAEToneMatched':float(err1[ov].mean())if ov.any() else None,
  'limitations':'Archival appearance distinct from measured 2026 geometry and dusk support. One mostly frontal perspective, approximate four-corner rectification, occluder masks manually defined. Color gain fitted on same sparse 2026 overlaps, no independent visual calibration. No replacement of original measured atlas; composite is a candidate only.'})
 print(s['way'],NW,NH,'eligible m2',rows[-1]['eligibleWallVisualAreaM2'],'gain',gain,'error',rows[-1]['overlapRGBMAEOriginal'],rows[-1]['overlapRGBMAEToneMatched'])
(O/'archival-fronts-public.json').write_text(json.dumps({'sources':rows,'totalArchiveTextureAreaM2':sum(r['eligibleWallVisualAreaM2']for r in rows),'licenseNotice':'Asia source image and any adaptations CC BY-SA 4.0, ScareCriterion12; Club CC0 1.0, ScareCriterion12. Preserve archival source provenance. The 2026 observed textures are separately based on Mapillary sources and should retain licenses already recorded by project.'},indent=2))
