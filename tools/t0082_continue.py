"""T0082 exact continuation from the frozen 12M checkpoint to 24M."""
from __future__ import annotations
import argparse,copy,gc,json,sys,time
from pathlib import Path
import torch
TOOLS=Path(__file__).resolve().parent;sys.path.insert(0,str(TOOLS))
import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import t0066_mtp_common as mtp
import t0073_common as common
import corpus_bridge_v4 as bridge
from experiment import assert_post_update_finite,parameter_digest,restore_rng,snapshot_rng
from pretraining_stream import IGNORE

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True)
 p.add_argument('--config',required=True,type=Path);p.add_argument('--plan',required=True,type=Path)
 p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
 p.add_argument('--start-step',required=True,type=int);p.add_argument('--device',default='cuda')
 p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 config=common.strict_load(a.config);plan=common.strict_load(a.plan)['plan']
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if state.get('step')!=a.start_step:raise RuntimeError('start step mismatch')
 if state.get('identity',{}).get('config_sha256')!=common.canonical_sha(config):raise RuntimeError('config identity mismatch')
 dataset=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256)
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':time.monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 torch.cuda.set_per_process_memory_fraction(.5,torch.cuda.current_device());torch.cuda.reset_peak_memory_stats(a.device)
 t50.configure_cuda();t56.set_reference_mode(False)
 model,family,optimizer,policy,objective=t52.build(config,a.device)
 model.load_state_dict(state['model']);optimizer.load_state_dict(copy.deepcopy(state['optimizer']));mtp.common.canonicalize_optimizer(optimizer);restore_rng(state['rng'])
 model.train();rows=[];started=time.perf_counter();stage('train',start=a.start_step)
 for item in plan[a.start_step:]:
  blocks=[dataset.read_block(i) for i in item['block_ids']];inputs,labels=t52.collate(blocks,a.device)
  t50.sync(a.device);t0=time.perf_counter();optimizer.zero_grad(set_to_none=True)
  output=objective(model,inputs,labels)
  if not torch.isfinite(output.total):raise FloatingPointError('nonfinite')
  output.total.backward()
  if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise FloatingPointError('nonfinite grad')
  optimizer.step();t50.sync(a.device);assert_post_update_finite(model,optimizer,f"step {item['step']+1}")
  rows.append({'step':item['step']+1,'content_after':item['content_after'],'seconds':time.perf_counter()-t0,'objective':float(output.total.detach())})
  if a.stage and len(rows)%8==0:stage('train',step=len(rows)+a.start_step,total=len(plan))
 stage('checkpoint')
 final=out/'checkpoint-final.pt'
 info=t52.atomic_checkpoint(final,{'identity':{'config_sha256':common.canonical_sha(config),'manifest_sha256':dataset.manifest_sha256},'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':snapshot_rng(a.device),'step':len(plan),'content_tokens':plan[-1]['content_after'],'source_start_step':a.start_step})
 result={'schema':'splot-t0082-continuation-v1','start_step':a.start_step,'steps':len(rows),'content_after':plan[-1]['content_after'],'wall_seconds':time.perf_counter()-started,'step_seconds_sum':sum(r['seconds'] for r in rows),'peak_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'peak_reserved_bytes':torch.cuda.max_memory_reserved(a.device),'checkpoint_sha256':info['sha256'],'checkpoint_bytes':info['bytes'],'history':rows,'test_blocks_read':False}
 common.write_json(out/'continuation.json',result);stage('done')
 if hb:hb.stop();print(json.dumps({k:result[k] for k in ('start_step','steps','content_after','wall_seconds','step_seconds_sum','peak_allocated_bytes','checkpoint_sha256')},indent=2))
if __name__=='__main__':main()
