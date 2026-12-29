"""Combine the source-only native tiles into coarse masked fallback atlases.
Native tile shaders supersede these in the final physical scene."""
import json,numpy as np
from PIL import Image
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
for reg in ('fifth','sixth'):
 stem=f'original-corridor-{reg}';g=R/f'{stem}-refined-deck-private.json';G=json.load(open(g));D=json.load(open(R/f'{stem}-native-deck-tile-metrics-private.json'))
 cols=[];masks=[]
 for q in D['tiles']:
  i=q['index'];cols.append(np.asarray(Image.open(R/f'{stem}-native-tile-{i}-atlas-private.jpg').convert('RGB')));masks.append(np.asarray(Image.open(R/f'{stem}-native-tile-{i}-mask-private.png').convert('L')))
 I=Image.fromarray(np.concatenate(cols,axis=1));M=Image.fromarray(np.concatenate(masks,axis=1));size=(int(np.ceil(G['physicalContextLengthM']/.05)),300)
 I.resize(size,Image.Resampling.LANCZOS).save(R/f'{stem}-refined-deck-source-atlas-private.jpg',quality=95,subsampling=0);M.resize(size,Image.Resampling.BOX).save(R/f'{stem}-refined-deck-source-mask-private.png')
 G.update(supportedAreaM2=D['sourceSupportedAreaM2'],supportedTexels=D['supportedTexels'],supportedFraction=float(sum(q['supportedTexels'] for q in D['tiles'])/sum(np.prod(q['texturePixels'])for q in D['tiles'])),sourceTrainingViewCount=max(q['sourceTrainingViews']for q in D['tiles']),atlasPixels=list(size),limits='Qualified source ground sections and explicitly inferred spans; exactly connected geometry. Rail between source shade/depth clusters inferred. Native source color, static mask and depth gated, unknown areas use physical stone fallback.')
 g.write_text(json.dumps(G,separators=(',',':')));print(reg,G['supportedAreaM2'],G['supportedFraction'])
