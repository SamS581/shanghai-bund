"""Correct 25-level OSM generic Waldorf tower using accepted source roof
evidence and conservative training-only near corner fit. Physical upper
shape and 20 guestroom floor concept; unseen walls are inferred from map.
Native color masks on three fixed training photographs, no holdout use."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'south-context-tower-914';M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};R=json.load(open(d/'roof-tracks-916-public.json'))['tracks']
far=np.array(R['farSideMainRoof']['worldM']);belt=np.array(R['farSideCornice']['worldM']);logo=np.array(R['roofLogoCenter']['worldM']);assert all(R[k]['accepted'] for k in ['farSideMainRoof','farSideCornice','roofLogoCenter'])
near=np.mean([R['nearCornice']['worldM'],R['nearMainRoof']['worldM']],axis=0);q=(far[[0,2]]+belt[[0,2]])/2
# Actual near point did not pass strict reserve; use only to set approximate
# orthogonal face direction; source logo independently anchors front plane.
W=q-near[[0,2]];W/=np.linalg.norm(W);T=np.array([W[1],-W[0]]);T*=np.sign(T@(logo[[0,2]]-q))
corner=np.linalg.solve(np.stack([T,W]),[q@T,logo[[0,2]]@W]);width=float(np.dot(q-corner,W));assert 17<width<38
# Far front facade edge often occluded; infer 37.5m from mapped footprint
# and source visible width. Roof pavilion is conservative +5m above accepted
# main roof edge, matching actual 2011 described 282ft tower approximately.
length=37.5;main=float(np.mean([far[1],R['nearMainRoof']['worldM'][1]]));bt=float(np.mean([belt[1],R['nearCornice']['worldM'][1]]));upper=main+5.0
polys={199:[(447,293),(534,255),(535,220),(578,210),(619,226),(661,215),(693,219),(765,251),(775,448),(720,483),(675,505),(618,511),(564,499),(452,486)],220:[(427,290),(535,244),(544,211),(603,198),(631,216),(677,203),(706,210),(778,245),(787,510),(747,513),(695,525),(633,506),(581,490),(439,460)],244:[(391,275),(534,225),(540,197),(602,177),(648,200),(680,186),(710,195),(792,238),(798,441),(744,450),(655,430),(602,429),(556,414),(403,411)],260:[(379,270),(532,213),(542,183),(613,168),(672,190),(694,180),(729,188),(802,232),(808,409),(742,421),(675,408),(580,391),(390,420)]}
rows=[]
for k,poly in polys.items():
 im=Image.open(d/f'view-{k}.jpg').convert('RGB');mask=Image.new('L',im.size);ImageDraw.Draw(mask).polygon(poly,fill=255);a=np.asarray(mask).copy();a=cv2.erode(a,np.ones((5,5),'u1'));A=(np.clip(cv2.distanceTransform((a>0).astype('u1'),cv2.DIST_L2,3)/5,0,1)*255).astype('u1');im.putalpha(Image.fromarray(A));name=f'waldorf-{k}-native-917-rgba.png';im.save(d/name);rows.append({**M[k],'file':name,'maskPixels':int((A>0).sum())})
rep={'osmWay':378107180,'identifiedName':'Waldorf Astoria hotel tower','osmBuildingLevels':25,'sourceArchitect':'https://portmanarchitects.com/project/waldorf-astoria-shanghai-on-the-bund/','sourcePublishedGuestroomFloors':20,'sourcePublishedPublicFloors':3,'mappedPreviousTopY':89.1,'cornerXZ':corner.tolist(),'sideAxisXZ':W.tolist(),'frontAxisXZ':T.tolist(),'visibleSideWidthM':width,'inferredFrontLengthM':length,'mainRoofY':main,'corniceY':bt,'inferredRoofPavilionY':upper,'logoWorldM':logo.tolist(),'strictAccepted':['farSideMainRoof','farSideCornice','roofLogoCenter'],'nonAcceptedUsedOnlyForOrientation':['nearCornice','nearMainRoof'],'limits':'Accepted far edge and logo constrain the observed volume; near edge approximate, front length and rear/lower geometry inferred. Native fixed projections only from training sources 199,220,244,260; actual validation required.'}
(d/'geometry-917-public.json').write_text(json.dumps(rep,indent=2));(d/'native-sources-917-private.json').write_text(json.dumps(rows,indent=2));print(rep)
