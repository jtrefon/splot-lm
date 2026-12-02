"""Fast T0082 24M plan from frozen block pages (no full block reads)."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
TOOLS=Path(__file__).resolve().parent;sys.path.insert(0,str(TOOLS))
import corpus_bridge_v4 as bridge,t0073_common as t73

def load(p):return json.loads(Path(p).read_text())
def write(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--stream',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--preflight-dir',required=True,type=Path);p.add_argument('--base-config',required=True,type=Path);args=p.parse_args()
 ds=bridge.V4Dataset.open(args.stream,args.manifest_sha256);m=load(args.stream/'manifest.json')
 content={}
 for page in m['block_pages']:
  if page['split']!='train':continue
  for line in (args.stream/page['path']).open():
   row=json.loads(line);content[row['block_id']]=row['content_tokens']
 print('content map',len(content))
 schedule=ds.schedule('train',8,42);plan=[];total=0;seen=set();batch=[];thresholds=(6000000,12000000,24000000);marks={}
 for entry in schedule.epoch_order(0):
  batch.append(entry)
  if len(batch)<8:continue
  ids=[x['block_id'] for x in batch];size=sum(content[i] for i in ids)
  if total+size>24010000:break
  plan.append({'step':len(plan),'block_ids':ids,'content_before':total,'content':size,'content_after':total+size})
  total+=size
  for i in ids:
   if i in seen:raise RuntimeError('repeat')
   seen.add(i)
  while thresholds and total>=thresholds[0]:
   marks[str(thresholds[0])]={'step':len(plan),'content_after':total};thresholds=thresholds[1:]
  if total>=24000000:break
  batch=[]
 if not 24000000<=total<=24010000:raise RuntimeError(f'bad total {total}')
 plan_doc={'schema':'splot-t0082-plan-v1','seed':42,'target':24000000,'total':total,'steps':len(plan),'unique_blocks':len(seen),'checkpoints':marks,'order_sha256':hashlib.sha256(t73.canonical([r['block_ids'] for r in plan])).hexdigest(),'plan':plan}
 path=args.preflight_dir/'plan-seed42.json';write(path,plan_doc)
 configs={}
 for arm in ('I0','I1'):
  cfg=load(args.preflight_dir/f'config-{arm}.json');configs[arm]={'path':str(args.preflight_dir/f'config-{arm}.json'),'sha256':t73.canonical_sha(cfg)}
 pair=t73.pair_identity({a:load(args.preflight_dir/f'config-{a}.json') for a in ('I0','I1')},42)
 ident={'schema':'splot-t0082-preflight-v1','manifest_sha256':ds.manifest_sha256,'panel_sha256':hashlib.sha256((args.preflight_dir.parent/'report'/'panel.json').read_bytes()).hexdigest(),'configs':configs,'plan':{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'total':total,'steps':len(plan),'unique_blocks':len(seen),'order_sha256':plan_doc['order_sha256'],'checkpoints':marks},'initial_pair':pair,'test_blocks_read':False}
 write(args.preflight_dir/'identity.json',ident)
 print(json.dumps({'total':total,'steps':len(plan),'marks':marks,'configs':configs,'pair':pair},indent=2))
if __name__=='__main__':main()
