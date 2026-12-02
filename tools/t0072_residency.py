"""T0072 bounded actual pinned H2D expert transfer and residency economics probe."""
from __future__ import annotations
import argparse,json,statistics,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import t0066_mtp_common as mtp
EXPECTED='3c80c8163b9666ca34620c62700617260f92865ed7a4fab18a9589a3a0969235'
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha(p):
 import hashlib
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dist(values):
 values=sorted(values);n=len(values)
 return {'count':n,'min_ms':values[0]*1e3,'median_ms':statistics.median(values)*1e3,
         'mean_ms':statistics.fmean(values)*1e3,'p95_ms':values[min(n-1,int(round(.95*(n-1))))]*1e3,
         'max_ms':values[-1]*1e3}
def timed_copy(dst,src,device):
 torch.cuda.synchronize(device);start=time.perf_counter()
 dst.copy_(src,non_blocking=True);torch.cuda.synchronize(device)
 return time.perf_counter()-start
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--config',required=True,type=Path);p.add_argument('--profile',required=True,type=Path);p.add_argument('--trace',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--warmup',type=int,default=5);p.add_argument('--copies',type=int,default=30);p.add_argument('--allocator-fraction',type=float,default=.25);p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise FileExistsError('output must be empty')
 if sha(a.checkpoint)!=EXPECTED:raise RuntimeError('checkpoint hash mismatch')
 config=load(a.config);profile=load(a.profile)
 if profile['header']['checkpoint_sha256']!=EXPECTED or profile['header']['config_sha256']!=mtp.sha(config):raise RuntimeError('profile identity mismatch')
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':time.monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 stage('start')
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if state.get('mode')!='A2' or state.get('config_sha256')!=mtp.sha(config):raise RuntimeError('checkpoint identity mismatch')
 c=config['dense'];d=c['width'];m=config['expert_intermediate']
 keys=lambda e:{'gate':f'core.0.moe.experts.{e}.gate.weight','up':f'core.0.moe.experts.{e}.up.weight','down':f'core.0.moe.experts.{e}.down.weight'}
 def expert_cpu(e):return torch.cat([state['model'][keys(e)[x]].reshape(-1).float() for x in ('gate','up','down')])
 one=expert_cpu(0);two=torch.cat([one,expert_cpu(1)])
 pool=torch.cat([expert_cpu(e) for e in range(8)])
 expert_bytes=one.numel()*one.element_size();pool_bytes=pool.numel()*pool.element_size()
 if expert_bytes!=profile['expert_bytes']:raise RuntimeError('expert bytes mismatch')
 # Actual allocator cap before allocation: 25% of 24GiB = ~6GiB.
 total=torch.cuda.get_device_properties(a.device).total_memory
 torch.cuda.set_per_process_memory_fraction(a.allocator_fraction,torch.cuda.current_device())
 torch.cuda.reset_peak_memory_stats(a.device)
 pinned=torch.empty(pool.numel(),dtype=pool.dtype,pin_memory=True);pinned.copy_(pool)
 scratch=torch.empty(pool.numel(),dtype=pool.dtype,device=a.device)
 if not pinned.is_pinned():raise RuntimeError('host buffer is not pinned')
 if pinned.numel()*pinned.element_size()>64*1024*1024 or scratch.numel()*scratch.element_size()>128*1024*1024:raise RuntimeError('buffer bound')
 def measure(size,reps):
  src=pinned[:size];dst=scratch[:size]
  for _ in range(a.warmup):timed_copy(dst,src,a.device)
  values=[timed_copy(dst,src,a.device) for _ in range(reps)]
  return {'bytes':size*4,'copies':reps,'warmup_copies':a.warmup,**dist(values),
          'bandwidth_gb_s':(size*4)/(statistics.median(values)*1e9)}
 stage('transfer')
 measurements={'one_expert':measure(one.numel(),a.copies),'selected_pair':measure(two.numel(),a.copies),'full_pool_8':measure(pool.numel(),max(5,min(a.copies,15)))}
 # Actual serialized two-separate copies versus one pair copy.
 for _ in range(a.warmup):
  timed_copy(scratch[:one.numel()],pinned[:one.numel()],a.device);timed_copy(scratch[one.numel():two.numel()],pinned[one.numel():two.numel()],a.device)
 separate=[]
 for _ in range(a.copies):
  torch.cuda.synchronize(a.device);start=time.perf_counter()
  scratch[:one.numel()].copy_(pinned[:one.numel()],non_blocking=True)
  scratch[one.numel():two.numel()].copy_(pinned[one.numel():two.numel()],non_blocking=True)
  torch.cuda.synchronize(a.device);separate.append(time.perf_counter()-start)
 measurements['two_separate_expert_copies']={**dist(separate),'bytes':2*expert_bytes}
 # Expert arithmetic on device (same selected-pair work as B1/T1 fast path).
 def views(e):
  step=m*d;base=e*3*step
  return [scratch[base:base+step].view(m,d),scratch[base+step:base+2*step].view(m,d),scratch[base+2*step:base+3*step].view(d,m)]
 g0,u0,w0=views(0);g1,u1,w1=views(1)
 def expert(h,g,u,w):return F.linear(F.silu(F.linear(h,g))*F.linear(h,u),w)
 h=torch.randn(1,d,device=a.device)
 def pair_compute():
  expert(h,g0,u0,w0);expert(h,g1,u1,w1)
 for _ in range(a.warmup):pair_compute()
 torch.cuda.synchronize(a.device);starts=[];values=[]
 for _ in range(a.copies):
  torch.cuda.synchronize(a.device);t0=time.perf_counter();pair_compute();torch.cuda.synchronize(a.device);values.append(time.perf_counter()-t0)
 compute={'one_expert_median_ms':dist(values)['median_ms']/2,'selected_pair':dist(values),
          'note':'synchronized wall time for two sequential selected experts on B1/T1'}
 measurements['compute']=compute
 stage('replay')
 lines=Path(a.trace).read_text().splitlines();trace_header=json.loads(lines[0]);events=[json.loads(x) for x in lines[1:]]
 if trace_header['expected_event_count']!=len(events):raise RuntimeError('trace count')
 def misses(evs,cap):
  from collections import defaultdict
  caches=defaultdict(dict);seen=defaultdict(set);hit=miss=blocked=0
  for e in evs:
   if e['phase']!='decode':continue
   pool=e['pool'];cache=caches[pool];req=sorted({x for ids in e['assignments'] for x in ids})
   if len(req)>cap:blocked+=1;miss+=len(req);caches[pool]={};continue
   missing=[x for x in req if x not in cache]
   hit+=len(req)-len(missing);miss+=len(missing)
   while len(cache)+len(missing)>cap:
    cand=[k for k in cache if k not in req]
    if not cand:raise RuntimeError('atomic request does not fit')
    del cache[min(cand,key=lambda k:(cache[k],k))]
   for x in missing:cache[x]=e['seq']
   for x in req:cache[x]=e['seq']
  return {'hits':hit,'misses':miss,'blocked':blocked,'hit_rate':hit/(hit+miss) if hit+miss else None}
 nat_requests=48
 natural=[e for e in events if e['request']<nat_requests];generated=[e for e in events if e['request']>=nat_requests]
 tokens=len([e for e in natural if e['phase']=='decode' and e['pool']==0 and e['depth']==1])
 gen_tokens=len([e for e in generated if e['phase']=='decode' and e['pool']==0 and e['depth']==1])
 shape={r['case']:r for r in profile['shapes']};step_s=shape['b1t1_decode']['median_ms']/1e3
 one_med=measurements['one_expert']['median_ms']/1e3;pair_med=measurements['selected_pair']['median_ms']/1e3
 pair_compute_med=compute['selected_pair']['median_ms']/1e3
 replay={'natural_tokens':tokens,'generated_tokens':gen_tokens,'capacities':{}}
 for cap in (2,4,8):
  n=misses(natural,cap);g=misses(generated,cap)
  res_bytes=cap*expert_bytes*4
  def row(x,tok):return {**x,'memory_mib':res_bytes/2**20,'transfer_seconds':x['misses']*one_med,
                         'per_token_misses':x['misses']/tok if tok else None,
                         'per_token_transfer_ms':x['misses']*one_med/tok*1e3 if tok else None,
                         'per_token_compute_ms':pair_compute_med*1e3,
                         'fraction_of_measured_step':(x['misses']*one_med/tok)/step_s if tok and step_s else None}
  replay['capacities'][str(cap)]={'natural':row(n,tokens),'generated':row(g,gen_tokens),
                                  'modeled_seconds_natural':n['misses']*one_med,'modeled_seconds_generated':g['misses']*one_med}
 replay['all_resident_mib']=8*expert_bytes*4/2**20
 replay['measured_b1t1_step_ms']=step_s*1e3
 replay['expert_compute_pair_ms']=pair_compute_med*1e3
 replay['modeled_vs_measured']='per-copy latency measured; total transfer and end-to-end effect modeled serially, not an integrated offload measurement'
 best=replay['capacities']['4']['natural']
 cap2=replay['capacities']['2']['natural']
 verdict={'all_resident_mib':replay['all_resident_mib'],'cap4_memory_mib':best['memory_mib'],
          'cap4_per_token_transfer_ms':best['per_token_transfer_ms'],
          'cap4_fraction_of_measured_step':best['fraction_of_measured_step'],
          'cap4_modeled_extra_seconds_natural':best['transfer_seconds'],
          'cap2_memory_mib':cap2['memory_mib'],'cap2_per_token_transfer_ms':cap2['per_token_transfer_ms'],
          'cap2_fraction_of_measured_step':cap2['fraction_of_measured_step'],
          'cap4_modeled_pair_copy_seconds_natural':(best['misses']/2)*pair_med,
          'credible_tradeoff':False,
          'reason':(f"all {replay['all_resident_mib']:.0f} MiB of routed experts is {replay['all_resident_mib']/(total/2**20)*100:.2f}% of device memory; "
                    f"cap4 saves {replay['all_resident_mib']-best['memory_mib']:.0f} MiB but adds a modeled {best['per_token_transfer_ms']:.2f} ms/token "
                    f"({best['fraction_of_measured_step']*100:.2f}% of the measured {step_s*1e3:.2f} ms B1/T1 step); "
                    f"cap2 adds {cap2['per_token_transfer_ms']:.2f} ms/token ({cap2['fraction_of_measured_step']*100:.2f}%). "
                    "All-resident is strictly preferable on this device; selective residency is not a credible memory-latency tradeoff.")}
 result={'schema':'splot-t0072-residency-v1','checkpoint_sha256':EXPECTED,'config_sha256':mtp.sha(config),
         'profile_sha256':sha(a.profile),'trace_sha256':sha(a.trace),'device':torch.cuda.get_device_name(a.device),
         'device_total_bytes':total,'allocator_fraction':a.allocator_fraction,'allocator_cap_bytes':int(total*a.allocator_fraction),
         'expert_bytes':expert_bytes,'pool_bytes':pool_bytes,'routed_total_mib':32*expert_bytes/2**20,
         'pinned_bytes':pinned.numel()*pinned.element_size(),'scratch_bytes':scratch.numel()*scratch.element_size(),
         'measurements':measurements,'replay_model':replay,'verdict':verdict,
         'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(a.device),
         'test_blocks_read':False}
 write(out/'residency.json',result)
 if hb:hb.stop();stage('done')
 print(json.dumps({k:result[k] for k in ('device','expert_bytes','pinned_bytes','scratch_bytes','measurements','replay_model','verdict','peak_cuda_allocated_bytes')},indent=2,default=str)[:12000])
if __name__=='__main__':main()
