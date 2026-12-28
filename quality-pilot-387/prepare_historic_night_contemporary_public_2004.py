"""Fetch two recent public visual references; DvTor8303 CC0 (2026) and
Ernest Jourdier CC BY 4.0 (2025). The latter is held separately for visual
palette corroboration only, not a training input."""
from pathlib import Path
import urllib.request,hashlib
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references');R.mkdir(parents=True,exist_ok=True)
sources=[
('bund-2026-dvtor8303.jpg','https://upload.wikimedia.org/wikipedia/commons/b/b9/Shanghai_Bund_at_night_20260417_%281%29.jpg','0253c8c2867450b500cb5b1d15a5044d1a5f426c74f2cd63804da02cac07ba1d'),
('bund-2025-jourdier.jpg','https://upload.wikimedia.org/wikipedia/commons/8/83/Bund_at_night_Shanghai.jpg','d2fc3935431dd775f5ff84154186f8d0a3899b52ead1a9cd788ae26d7d66f827')]
for name,url,sha in sources:
 p=R/name
 if not p.exists():
  req=urllib.request.Request(url,headers={'User-Agent':'ShanghaiBundHistoricalVisualStudy/1.0'})
  data=urllib.request.urlopen(req,timeout=60).read()
  assert hashlib.sha256(data).hexdigest()==sha
  p.write_bytes(data)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
