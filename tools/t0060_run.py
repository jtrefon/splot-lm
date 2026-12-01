"""T0060 fresh 9M plans and matched runs on the eligible v4 cohort."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import t0056_pretraining as t56
from pretraining_stream_v3 import canonical

TARGET=9_000_000
MAX=9_010_000
MILESTONES=(1_000_000,5_000_000,9_000_000)

def plan_for(dataset,content,seed,batch_size=8):
    schedule=dataset.schedule('train',batch_size,seed)
    plan=[];total=0;seen=set();batch=[]
    for entry in schedule.epoch_order(0):
        batch.append(entry)
        if len(batch)<batch_size:continue
        ids=[e['block_id'] for e in batch]
        amount=sum(content[str(i)] for i in ids)
        if total+amount>MAX:break
        plan.append({'step':len(plan),'block_ids':ids,'content_before':total,'content':amount,'content_after':total+amount,'epochs':[e['epoch'] for e in batch],'repeats':[e['repeat'] for e in batch],'groups':[e['group_id'] for e in batch]})
        total+=amount
        for i in ids:
            if i in seen:raise RuntimeError('repeated block')
            seen.add(i)
        batch=[]
    if total<TARGET:raise RuntimeError(f'insufficient content {total}')
    return plan,total

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--content',required=True,type=Path);p.add_argument('--config-splot',required=True,type=Path);p.add_argument('--config-dense',required=True,type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--arm',choices=('splot','dense'),required=True);p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    import corpus_bridge_v4 as bridge
    ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);content=json.loads(a.content.read_text());plan,total=plan_for(ds,content,a.seed)
    if a.plan_only:
        print(json.dumps({'seed':a.seed,'steps':len(plan),'content_targets':total},indent=2));return
    cfg=t56.load_config(a.config_splot if a.arm=='splot' else a.config_dense)
    r=t56.train_arm(cfg,ds,plan,out=a.out/a.arm,device=a.device,milestones=MILESTONES)
    r['t0060_seed']=a.seed;r['t0060_content_targets']=total;r['t0060_cohort_manifest']=a.manifest_sha256
    (a.out/a.arm/'run.json').write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'seed':a.seed,'steps':r['steps'],'content_targets':total,'final_bpb':r['validation_final']['total']['content_bpb'],'step_seconds':r['step_seconds_sum']},indent=2))
if __name__=='__main__':main()
