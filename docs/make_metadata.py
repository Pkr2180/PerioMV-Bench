"""Checksums and Croissant-style (MLCommons) JSON-LD metadata."""
import hashlib, json, glob, os
fs = sorted(glob.glob("data/*") + glob.glob("weights/*")); H = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in fs}
open("SHA256SUMS", "w").write("".join(f"{h}  {f}\n" for f, h in H.items()))
json.dump({"@context": {"@vocab": "https://schema.org/", "sc": "https://schema.org/", "cr": "http://mlcommons.org/croissant/"}, "@type": "sc:Dataset", "name": "PerioMV-Bench", "version": "1.0.0",
  "description": "Fully synthetic benchmark: five simulated intraoral radiographs per three-tooth segment with exact bone-loss maps, intrabony defect labels and simulated six-site charts, under seven imaging conditions.",
  "license": "https://creativecommons.org/licenses/by/4.0/", "creator": {"@type": "Person", "name": "Pradeep Kumar Yadalam", "email": "Pradeepkumar.sdc@saveetha.com"},
  "keywords": ["periodontitis", "alveolar bone loss", "intrabony defect", "synthetic data", "multi-view", "domain shift", "benchmark"],
  "distribution": [{"@type": "cr:FileObject", "@id": os.path.basename(f), "name": os.path.basename(f), "contentUrl": f, "encodingFormat": "text/csv" if f.endswith("csv") else "application/json" if f.endswith("json") else "application/octet-stream" if f.endswith("pt") else "application/x-npz", "sha256": h, "contentSize": f"{os.path.getsize(f)} B"} for f, h in H.items()]}, open("croissant.json", "w"), indent=1)
print(len(fs), "files hashed")
