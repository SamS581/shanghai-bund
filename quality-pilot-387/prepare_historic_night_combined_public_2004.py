"""Fetch verified public-domain (CC0) visual references, no private photos."""
from pathlib import Path
import urllib.request,hashlib
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references');R.mkdir(parents=True,exist_ok=True)
sources=[
('hsbc-customs-2014-luyken.jpg','https://upload.wikimedia.org/wikipedia/commons/f/f6/2014.11.15.192034_HSBC_Building_Customs_House_Bund_night_Shanghai.jpg','29c3d07dee2361143ca200cbfe6c0f938e6cdbdd93ab24b95390b759d740adcc'),
('hsbc-dome-2014-luyken.jpg','https://upload.wikimedia.org/wikipedia/commons/a/a1/2014.11.15.192101_Dome_HSBC_Building_Bund_night_Shanghai.jpg','3f112302f12087a1a20c5f60e4c948df8e69e2d6fd07ed618786ee1f6c87a61c')]
for name,url,sha in sources:
 p=R/name
 if not p.exists():
  req=urllib.request.Request(url,headers={'User-Agent':'ShanghaiBundHistoricalVisualStudy/1.0'})
  data=urllib.request.urlopen(req,timeout=60).read()
  assert hashlib.sha256(data).hexdigest()==sha
  p.write_bytes(data)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
