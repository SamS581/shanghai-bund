"""Pack previously licensed real night facade textures for projection onto
existing measured/same-region-inferred west surfaces, not planar geometry.
Use atlas occupancy and alpha to clip to the physical 3D facade."""
import json
from pathlib import Path
from PIL import Image
src=Path('historic-daynight');m=json.load(open(src/'historic-facade-manifest.json'));rows=[q for q in m['rows'] if q.get('photoNight')];W,H=3072,2304;tile=768;atlas=Image.new('RGBA',(W,H),(0,0,0,0));out=[]
for i,q in enumerate(rows):
 im=Image.open(src/q['photoNight']).convert('RGBA');im.thumbnail((tile-12,tile-12),Image.Resampling.LANCZOS);x=i%4*tile+6;y=i//4*tile+6;atlas.paste(im,(x,y))
 # normalized bottom-left UV since source texture is vertically flipped.
 rect=[x/W,1-(y+im.height)/H,im.width/W,im.height/H]
 out.append({'id':q['id'],'frontXZ':q['frontXZ'],'tangentXZ':q['tangentXZ'],'eastNormalXZ':q['eastNormalXZ'],'widthM':q['widthM'],'baseY':q['baseY']+q.get('photoBaseHeightM',0),'topY':q['baseY']+q['modeledFacadeHeightM'],'rect':rect,'planeToleranceM':2.15,'sourceTexture':q['photoNight']})
atlas.save('historic-night-facet-atlas.webp',quality=91,method=3)
json.dump({'source':'Previously licensed historic night facade photographs; fitted world front lines from Mapillary training stereo','atlasFile':'historic-night-facet-atlas.webp','rows':out,'default':False,'limits':'Photo UV reprojected onto existing reconstructed west 3D surfaces within a fitted front-plane tolerance. Real night colors but approximate geometry and facade UV, no roof/occluded color claims. Not a complete nighttime survey.'},open('historic-night-facet-atlas.json','w'),indent=2);print('atlas',len(out))
