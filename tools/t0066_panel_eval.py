"""Re-evaluate fixed T0060 panel metrics from a saved T0066 checkpoint."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import t0058_diagnostics as t58
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset-root',required=True,type=Path)
p.add_argument('--manifest-sha256',required=True)
p.add_argument('--config',required=True,type=Path)
p.add_argument('--panel',required=True,type=Path)
p.add_argument('--checkpoint',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--device',default='cuda')
a=p.parse_args()
ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);cfg=mtp.load(a.config);panel=mtp.load(a.panel)
blocks=[ds.read_block(i) for i in panel['block_ids']];meta=t58.segment_metadata(ds)
model,_,_,_=mtp.build(cfg,a.device,a.checkpoint);model.eval()
r=mtp.evaluate_panel(model,blocks,cfg,meta,a.device)
mtp.write(a.out,r);print(mtp.json.dumps(r,indent=2)[:4000])
