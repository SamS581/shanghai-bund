"""Prepare calibrated CC0 2025 actual light/stone source on an undistorted
sensor. Conservative architectural region masks; no sky, people, moving
objects, streetlamp or saturated dial colors. No view-facing image."""
import cv2,numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'customs-cc0-night-1165/architecture-1176';d.mkdir(exist_ok=True);Q=json.load(open(d.parent/'registration-1165-private.json'));src=p/'north-night-context-1158/context-original-09.jpg';im=np.asarray(Image.open(src).convert('RGB'));nativeH,nativeW=im.shape[:2]
W,H=2400,1600;yy,xx=np.mgrid[:H,:W].astype('f4');u=(xx+.5)*1500/W-.5;v=(yy+.5)*1000/H-.5;f=Q['K'][0][0];x=(u-750)/f;y=(v-500)/f;rad=1+Q['radialK1']*(x*x+y*y);mx=(x*rad*f+750).astype('f4');my=(y*rad*f+500).astype('f4');rgb=cv2.remap(im,mx*nativeW/1500,my*nativeH/1000,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
polys={'HSBC':[
[(205,564),(220,550),(238,537),(254,531),(259,510),(268,496),(276,498),(284,521),(294,534),(310,548),(318,568),(326,591),(328,616),(314,632),(305,649),(270,659),(221,670),(184,673),(176,649),(191,620),(185,597)],
[(135,642),(183,625),(184,675),(218,680),(227,700),(204,711),(190,722),(162,715),(144,704),(111,711),(91,704),(108,682)]],
'Customs':[
[(331,568),(347,566),(350,508),(379,493),(410,491),(436,506),(438,458),(455,444),(475,453),(480,389),(493,381),(498,299),(542,281),(521,262),(534,258),(542,229),(563,219),(581,231),(585,258),(594,271),(593,289),(608,300),(609,377),(622,393),(615,433),(649,443),(668,470),(668,483),(709,485),(725,478),(752,477),(774,484),(775,507),(759,538),(716,546),(703,572),(701,646),(682,655),(672,684),(649,712),(622,707),(608,735),(576,743),(560,709),(539,727),(512,725),(487,732),(454,722),(432,728),(398,721),(375,715),(352,721),(330,713)]],
'nearNorth':[
[(710,566),(751,545),(785,499),(810,478),(822,453),(840,455),(845,481),(885,493),(914,489),(915,531),(927,538),(947,513),(964,520),(973,550),(985,569),(985,640),(966,636),(948,639),(922,645),(908,643),(905,586),(886,584),(879,627),(863,642),(846,641),(824,648),(803,652),(776,649),(761,670),(737,666),(714,678)],
[(1002,574),(1055,562),(1056,548),(1392,501),(1407,517),(1422,555),(1420,645),(1395,647),(1361,638),(1330,632),(1290,646),(1250,653),(1210,659),(1185,650),(1145,662),(1120,666),(1090,648),(1064,659),(1034,651),(1002,666)]]
}
rows=[]
for k,pol in polys.items():
 M=np.zeros((1000,1500),'u1')
 for poly in pol:cv2.fillPoly(M,[np.array(poly,'i4')],255)
 if k=='Customs':
  # preserve modeled clock disk and allow actual adjacent stone only
  cv2.ellipse(M,(520,334),(24,30),0,0,360,0,-1);cv2.ellipse(M,(576,336),(30,31),0,0,360,0,-1)
  # green lens flare
  cv2.circle(M,(624,361),13,0,-1)
 if k=='nearNorth':cv2.rectangle(M,(866,566),(921,667),0,-1)
 # distances in original display pixel units, then radial remapping.
 dist=cv2.distanceTransform(M,cv2.DIST_L2,3);alpha=cv2.remap(np.clip(dist/5.,0,1),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 # Source foliage mask where near lower bound and very dark green; no
 # automatic alteration of real windows or dark relief farther above.
 valid=~((my>640)&(rgb[:,:,1]>1.12*rgb[:,:,0])&(rgb[:,:,0]<42));alpha*=valid
 file=d/f'{k}-source-1176-rgba.png';Image.fromarray(np.dstack([rgb,(alpha*255+.5).astype('u1')])).save(file)
 target={'HSBC':['landmark 178407325 part'],'Customs':['landmark 178407318 part'],'nearNorth':['landmark 178405872 part']}[k]
 rows.append({'key':k,'targetPrefixes':target,'mode':'night','sourceFile':str(file),'sourceAttribution':'2025 CC0, https://commons.wikimedia.org/wiki/File:The_Bund_by_night_20250503-2.jpg','imageSize':[W,H],'intrinsicsNormalized':[f/1500,f/1000,.5,.5],'rotationWorldToCamera':Q['R'],'cameraWorldM':Q['cameraWorldM'],'sourceNativeMaskedPixels':int((alpha>.5).sum())})
(d/'manifest.json').write_text(json.dumps({'sources':rows,'limits':'Manual source mask with calibrated camera radial undistortion, source 2025 light state. Visibility has not yet been rendered, no texture applied.'},indent=2));(d/'source-1176-public.json').write_text(json.dumps({'groups':[{'key':q['key'],'sourceNativeMaskedPixels':q['sourceNativeMaskedPixels']} for q in rows],'limits':'Actual CC0 source, conservative per-architecture masks; camera calibrated from Customs landmarks, other geometry must pass actual visibility and independent rendered validation.'},indent=2));print([(q['key'],q['sourceNativeMaskedPixels']) for q in rows])
