"""Source-native night skyline silhouette drawn from public training photo.
Dark building interiors stay opaque, sky beyond actual roof outlines transparent.
No alternate generated photo, real tower lights preserved."""
import numpy as np,cv2,json
from PIL import Image,ImageOps
from pathlib import Path
p=Path('quality-pilot-387');out=p/'native-night-396';out.mkdir(exist_ok=True);s=json.load(open(p/'assets/night/physical-calibration-396.json'))['sources'][0]
im=ImageOps.exif_transpose(Image.open(p/'assets/night'/s['source'])).convert('RGB');W,H=2400,1600;I=np.asarray(im.resize((W,H),Image.Resampling.LANCZOS));mask=np.zeros((H,W),'u1')
def poly(points,value=255):cv2.fillPoly(mask,[np.rint(np.array(points)*[W/1200,H/800]).astype('i4')],value)
# Main city outline and bank from the public source, with real dark roofline.
poly([(0,583),(45,579),(73,570),(102,580),(140,570),(150,550),(168,501),(224,499),(226,468),(239,467),(251,473),(266,490),(275,475),(290,473),(298,446),(306,461),(315,474),(353,476),(362,471),(377,479),(398,482),(402,446),(435,446),(452,440),(464,452),(485,471),(509,499),(513,438),(539,436),(546,500),(567,515),(583,516),(602,503),(627,502),(628,404),(665,405),(675,473),(681,468),(682,396),(706,393),(725,402),(740,448),(771,454),(781,323),(811,322),(819,450),(834,440),(853,438),(872,442),(883,459),(904,481),(921,465),(934,461),(936,439),(951,434),(972,441),(988,520),(1010,514),(1030,534),(1045,532),(1080,536),(1099,530),(1144,544),(1173,550),(1200,553),(1200,591),(1040,594),(900,599),(700,601),(500,604),(300,605),(150,601),(0,599)])
# Pearl Tower shaft and spheres, narrow antenna visible in source.
poly([(434,156),(438,156),(435,228),(436,234),(435,254),(438,258),(438,273),(435,301),(447,310),(452,325),(444,342),(435,351),(436,439),(446,482),(399,482),(414,438),(419,348),(410,343),(403,329),(405,314),(416,304),(422,291),(425,274),(422,268),(425,257),(428,230),(429,190)])
# SWFC aperture, Jin Mao roof and Shanghai Tower.
poly([(684,350),(722,347),(724,398),(737,407),(738,491),(682,491),(680,397)])
poly([(691,357),(716,355),(714,374),(693,378)],0)
poly([(694,377),(703,378),(707,393),(728,402),(738,492),(681,492),(686,398)])
poly([(775,264),(801,261),(803,296),(806,325),(812,365),(816,411),(820,449),(773,449),(775,365),(773,326)])
# Edge only feathering. Actual lights and source-specific dark silhouettes
# stay visible. Crop off water and avoid fake reflected source geometry.
mask=cv2.GaussianBlur(mask,(3,3),.65);Image.fromarray(np.dstack([I,mask])).save(out/'night-color.png',compress_level=4)
print('actual color mask pixels',int((mask>127).sum()))
