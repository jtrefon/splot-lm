"""T0072 reference expert-residency profile, trace and locality replay."""
from __future__ import annotations
import argparse,hashlib,json,statistics,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from splot.dense import segments
EXPECTED='3c80c8163b9666ca34620c62700617260f92865ed7a4fab18a9589a3a0969235'
PHASES={'prefill','decode'}
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_tokens(t):return hashlib.sha256(json.dumps(list(t),separators=(',',':')).encode()).hexdigest()
def build_model(config,device,checkpoint):
 state=torch.load(checkpoint,map_location='cpu',weights_only=True)
 if sha(checkpoint)!=EXPECTED:raise RuntimeError('checkpoint hash mismatch')
 t50.configure_cuda();torch.manual_seed(config['training']['seed']);model,_,_=t50.build_model(config,device);model.load_state_dict(state['model']);model.eval();return model,state
def prompt_tokens(ds,row):
 b=ds.read_block(row['block_id']);inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True);toks=[b['input_ids'][i] for i in runs[0][1]][:512]
 if hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest()!=row['token_sha256']:raise RuntimeError('prompt hash mismatch')
 return toks
def expert_bytes(model):
 pool0=model.core[0].moe
 one=sum(p.numel()*p.element_size() for p in pool0.experts[0].parameters())
 shared=sum(p.numel()*p.element_size() for p in pool0.shared.parameters())
 router=sum(p.numel()*p.element_size() for p in pool0.router.parameters())
 pools=sum(1 for _ in model.core)
 inventory=[{'pool':b,'expert':e,'bytes':one} for b in range(pools) for e in range(len(pool0.experts))]
 total=sum(p.numel()*p.element_size() for p in model.parameters())
 return one,shared,router,total,inventory
def split_route(route,T):
 out=[None]*T
 for idx,ids in zip(route.indices.tolist(),route.selected.tolist()):out[int(idx)]=ids
 if any(v is None for v in out):raise RuntimeError('route does not cover all tokens')
 return out
def advance(model,prefix,tokens,request,phase,events,side=None):
 start=0 if prefix is None else prefix['length']
 device=next(model.parameters()).device
 x=torch.tensor([tokens],dtype=torch.long,device=device);doc=torch.zeros_like(x)
 pos=torch.arange(start,start+len(tokens),device=device)[None,:];valid=torch.ones_like(x,dtype=torch.bool)
 with torch.no_grad():out=model(x,doc,pos,valid,loops=2,readouts=(2,),cache=None if prefix is None else prefix['cache'],use_cache=True)
 rows=[]
 for (key,route) in out.routing:
  stage,depth,pool=key
  if stage!='C':continue
  row={'seq':len(events),'request':request,'phase':phase,'pool':pool,'depth':depth,
       'assignments':split_route(route,len(tokens)),'logical_tokens':len(tokens)}
  events.append(row)
  if side is not None:side.append(row)
 logits=out.logits[2][0];return {'length':start+len(tokens),'cache':out.cache,'next':logits[-1]},logits
def workload(model,tokens,ctx,cont,request,kind,events):
 prefix,logits=advance(model,None,tokens[:ctx],request,'prefill',events)
 generated=[]
 if kind=='natural':
  for token in tokens[ctx:ctx+cont]:
   prefix,logits=advance(model,prefix,[int(token)],request,'decode',events)
 else:
  for _ in range(cont):
   token=int(torch.argmax(prefix['next']).item());generated.append(token)
   prefix,logits=advance(model,prefix,[token],request,'decode',events)
 return {'request':request,'kind':kind,'context':ctx,'continuation':cont,
         'output_sha256':sha_tokens(generated),'generated_unique':len(set(generated)) if generated else None,
         'generated_total':len(generated)}
def validate(header,events,path):
 if header.get('schema')!='splot.expert-residency.v1':raise ValueError('schema')
 if header.get('expected_event_count')!=len(events):raise ValueError('event count')
 if not 1<=len(events)<=32768:raise ValueError('events bound')
 if len(header.get('expert_inventory',[]))>256:raise ValueError('inventory bound')
 for i,e in enumerate(events):
  if e.get('seq')!=i:raise ValueError('seq')
  if set(e)!={'seq','request','phase','pool','depth','assignments','logical_tokens'}:raise ValueError('keys')
  if e.get('phase') not in PHASES:raise ValueError('phase')
  if not (0<=e.get('pool',-1)<4 and e.get('depth') in (1,2)):raise ValueError('pool/depth')
  if len(e.get('assignments',[]))!=e.get('logical_tokens'):raise ValueError('assignment length')
  if not 0<=e.get('logical_tokens',0)<=512:raise ValueError('rows')
  for ids in e['assignments']:
   if len(ids)!=2 or len(set(ids))!=2 or any(not 0<=v<8 for v in ids):raise ValueError('top-k')
 if Path(path).stat().st_size>32*1024*1024:raise ValueError('size')
 return {'events':len(events),'bytes':Path(path).stat().st_size,'passed':True}
def replay(events,inventory,capacity,policy,mode='all'):
 if mode=='decode':events=[e for e in events if e['phase']=='decode']
 one=next(row['bytes'] for row in inventory);caches=defaultdict(dict);seen=defaultdict(set)
 hits=misses=evictions=blocked=streamed=cold=warm=assign_total=0;peak=0
 per_pool=defaultdict(lambda:{'hits':0,'misses':0,'evictions':0,'blocked_calls':0})
 for e in events:
  if policy=='reset' and e['phase']=='prefill':caches=defaultdict(dict)
  pool=e['pool'];cache=caches[pool];req=sorted({x for ids in e['assignments'] for x in ids})
  assign_total+=len(req)
  if len(req)>capacity:
   # Declared streaming fallback: the atomic set cannot fit; no intra-call reuse.
   blocked+=1;streamed+=len(req);misses+=len(req);per_pool[pool]['misses']+=len(req);per_pool[pool]['blocked_calls']+=1
   new=set(req)-seen[pool];cold+=len(new);warm+=len(req)-len(new);seen[pool]|=set(req)
   caches[pool]={};continue
  missing=[x for x in req if x not in cache]
  for x in missing:
   if x in seen[pool]:warm+=1
   else:cold+=1
   seen[pool].add(x)
  misses+=len(missing);per_pool[pool]['misses']+=len(missing)
  hits+=len(req)-len(missing);per_pool[pool]['hits']+=len(req)-len(missing)
  # Pin the current request, evict only non-required experts.
  while len(cache)+len(missing)>capacity:
   candidates=[k for k in cache if k not in req]
   if not candidates:raise RuntimeError('atomic request does not fit')
   victim=min(candidates,key=lambda k:(cache[k],k));del cache[victim];evictions+=1;per_pool[pool]['evictions']+=1
  for x in missing:cache[x]=e['seq']
  for x in req:cache[x]=e['seq']
  peak=max(peak,sum(len(c)*one for c in caches.values()))
 return {'capacity_experts_per_pool':capacity,'capacity_bytes_per_pool':capacity*one,'policy':policy,'mode':mode,
         'hits':hits,'misses':misses,'evictions':evictions,'blocked_over_capacity_calls':blocked,'streamed_experts':streamed,
         'cold_misses':cold,'warm_misses':warm,'assignment_total':assign_total,
         'hit_rate':hits/(hits+misses) if hits+misses else None,
         'transferred_bytes':misses*one,'peak_resident_bytes':peak,'expert_bytes':one,
         'per_pool':{str(k):v for k,v in sorted(per_pool.items())}}
def oracle(events,inventory,capacity):
 events=[e for e in events if e['phase']=='decode']
 one=next(row['bytes'] for row in inventory);caches=defaultdict(list);hits=misses=0
 uses=defaultdict(list)
 for i,e in enumerate(events):
  for expert in sorted({x for ids in e['assignments'] for x in ids}):uses[(e['pool'],expert)].append(i)
 cursor=defaultdict(int)
 for i,e in enumerate(events):
  pool=e['pool'];cache=caches[pool];req=sorted({x for ids in e['assignments'] for x in ids})
  if len(req)>capacity:raise RuntimeError('oracle request exceeds capacity')
  missing=[x for x in req if x not in cache]
  hits+=len(req)-len(missing);misses+=len(missing)
  while len(cache)+len(missing)>capacity:
   candidates=[k for k in cache if k not in req]
   far=max(candidates,key=lambda k:(uses[(pool,k)][cursor[(pool,k)]] if cursor[(pool,k)]<len(uses[(pool,k)]) else 10**9,k))
   cache.remove(far)
  cache.extend(missing)
  for expert in req:cursor[(pool,expert)]+=1
 return {'capacity_experts_per_pool':capacity,'uniform_size_clairvoyant_hits':hits,'misses':misses,
         'hit_rate':hits/(hits+misses) if hits+misses else None,'transferred_bytes':misses*one,
         'note':'decode-only uniform-size next-use oracle; not a heterogeneous-size optimality proof'}
def reuse(events,workloads):
 out={}
 for lvl in (1,2):
  per_pool={}
  for pool in range(4):
   by_req=defaultdict(list)
   for e in events:
    if e['pool']==pool and e['depth']==lvl and e['phase']=='decode':
     by_req[e['request']].append({x for ids in e['assignments'] for x in ids})
   total=hit=0
   for sets in by_req.values():
    for a,b in zip(sets,sets[1:]):
     total+=1;hit+=len(a&b)>0
   per_pool[str(pool)]={'pairs':total,'overlap_rate':hit/total if total else None}
  out[f'depth{lvl}']=per_pool
 depth_total=0;depth_hit=0;depth_pools={}
 for pool in range(4):
  total=hit=0
  for req in sorted({e['request'] for e in events}):
   a=[e for e in events if e['request']==req and e['pool']==pool and e['phase']=='decode' and e['depth']==1]
   b=[e for e in events if e['request']==req and e['pool']==pool and e['phase']=='decode' and e['depth']==2]
   for x,y in zip(a,b):
    for p,q in zip(x['assignments'],y['assignments']):
     total+=1;hit+=bool(set(p)&set(q))
  depth_pools[str(pool)]={'positions':total,'overlap_rate':hit/total if total else None}
  depth_total+=total;depth_hit+=hit
 out['r1_r2_same_position']={'positions':depth_total,'overlap_rate':depth_hit/depth_total if depth_total else None,'per_pool':depth_pools}
 return out
def shape_probe(model,tokens,repeats=3):
 device=next(model.parameters()).device;model.disable_sparse_fast_decode();rows=[]
 cases=[('b1t1_decode','decode',1,128),('b1t2_verify','decode',2,128),('b1t3_verify','decode',3,128),
        ('prefill128','prefill',128,0),('prefill384','prefill',384,0),('prefill512','prefill',512,0)]
 for name,mode,T,prefix_len in cases:
  times=[]
  for _ in range(repeats):
   try:
    if mode=='decode':
     prefix,_=advance(model,None,tokens[:prefix_len],900,'prefill',[])
     torch.cuda.synchronize(device);start=time.perf_counter()
     advance(model,prefix,tokens[prefix_len:prefix_len+T],900,'decode',[])
    else:
     torch.cuda.synchronize(device);start=time.perf_counter()
     advance(model,None,tokens[:T],900,'prefill',[])
    torch.cuda.synchronize(device);times.append(time.perf_counter()-start)
   finally:
    torch.cuda.synchronize(device)
  probe=[]
  if mode=='decode':
   prefix,_=advance(model,None,tokens[:prefix_len],901,'prefill',[])
   advance(model,prefix,tokens[prefix_len:prefix_len+T],901,'decode',probe)
  else:
   advance(model,None,tokens[:T],901,'prefill',probe)
  calls=Counter();ids=defaultdict(set)
  for e in probe:
   calls[(e['pool'],e['depth'])]+=1
   ids[(e['pool'],e['depth'])]|={x for row in e['assignments'] for x in row}
  selected=sum(len({x for row in e['assignments'] for x in row}) for e in probe)
  dense=8*len(probe)
  rows.append({'case':name,'batch':1,'tokens':T,'mode':mode,
               'median_ms':statistics.median(times)*1e3,'repeats':repeats,
               'routing_calls':len(probe),'per_pool_depth_calls':{str(k):v for k,v in sorted(calls.items())},
               'unique_selected_total':sum(len(v) for v in ids.values()),
               'selected_expert_invocations':selected,'dense_mask_expert_invocations':dense,
               'selected_fraction_of_dense_mask':selected/dense if dense else None})
 return rows
def profiler(model,tokens,ctx,steps,fast):
 from torch.profiler import profile,ProfilerActivity
 prefix,_=advance(model,None,tokens[:ctx],999,'prefill',[])
 model.enable_sparse_fast_decode() if fast else model.disable_sparse_fast_decode();model.reset_sparse_fast_decode_stats()
 torch.cuda.synchronize();start=time.perf_counter()
 with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False) as prof:
  st=prefix
  for token in tokens[ctx:ctx+steps]:st,_=advance(model,st,[int(token)],999,'decode',[])
  torch.cuda.synchronize()
 wall=time.perf_counter()-start
 rows=[];device_total=0.0
 for event in prof.key_averages():
  dev=float(getattr(event,'self_device_time_total',0.0) or 0.0);device_total+=dev
  if event.key in ('aten::nonzero','aten::item','aten::_local_scalar_dense','aten::equal','cudaStreamSynchronize','cudaDeviceSynchronize') or 'nonzero' in event.key:
   rows.append({'name':event.key,'count':event.count,'cpu_time_total_us':event.cpu_time_total,'device_time_total_us':dev})
 top=sorted(({'name':e.key,'count':e.count,'device_time_us':float(getattr(e,'self_device_time_total',0.0) or 0.0)}
             for e in prof.key_averages()),key=lambda x:-x['device_time_us'])[:8]
 stats=model.sparse_fast_decode_stats()
 return {'system':'fast' if fast else 'reference','steps':steps,'wall_seconds':wall,
         'selected_ops':sorted(rows,key=lambda x:x['name']),'device_time_total_us':device_total,
         'top_device_ops':top,'dispatch_stats':stats,
         'nonzero_calls':sum(r['count'] for r in rows if 'nonzero' in r['name']),
         'cuda_sync_calls':sum(r['count'] for r in rows if 'cuda' in r['name'].lower() and 'synchronize' in r['name'].lower())}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--config',required=True,type=Path);p.add_argument('--panel',required=True,type=Path);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prompts',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise FileExistsError('output must be empty')
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':time.monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 stage('start')
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);config=mtp.load(a.config);panel=mtp.load(a.panel);prompts=mtp.load(a.prompts)
 model,state=build_model(config,a.device,a.checkpoint)
 if state.get('mode')!='A2' or state.get('config_sha256')!=mtp.sha(config) or state.get('manifest_sha256')!=ds.manifest_sha256 or state.get('panel_sha256')!=mtp.sha(panel):raise RuntimeError('checkpoint identity mismatch')
 one,shared,router,total,inventory=expert_bytes(model)
 header={'schema':'splot.expert-residency.v1','checkpoint_sha256':EXPECTED,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'synthetic':False,'expert_inventory':inventory,'shared_bytes':shared,'router_bytes':router,'non_expert_bytes':total-len(inventory)*one-4*shared-4*router,'workload_id':'t0072-natural-and-generated','expected_event_count':0}
 stage('trace');events=[];workloads=[];request=0;all_rows=prompts['old_prompts']+prompts['new_prompts']
 for row in all_rows:
  toks=prompt_tokens(ds,row)
  for ctx,cont in ((128,32),(384,64)):
   workloads.append(workload(model,toks,ctx,cont,request,'natural',events));request+=1
 for row in all_rows[:8]:
  toks=prompt_tokens(ds,row)
  for ctx,cont in ((128,32),(384,64)):
   workloads.append(workload(model,toks,ctx,cont,request,'generated',events));request+=1
 header['expected_event_count']=len(events)
 raw=out/'trace-raw.jsonl';raw.write_text(json.dumps(header,sort_keys=True)+'\n'+''.join(json.dumps(e,sort_keys=True)+'\n' for e in events))
 valid=validate(header,events,raw)
 nat_requests=len(all_rows)*2
 natural=[e for e in events if e['request']<nat_requests];generated=[e for e in events if e['request']>=nat_requests]
 stage('aggregate')
 def agg(evs):
  counts=Counter();unique=defaultdict(set);calls=defaultdict(int);tokens=defaultdict(int)
  for e in evs:
   for ids in e['assignments']:
    for x in ids:counts[(e['pool'],x)]+=1;unique[e['pool']].add(x)
   calls[(e['pool'],e['depth'],e['phase'])]+=1;tokens[(e['pool'],e['depth'],e['phase'])]+=e['logical_tokens']
  return {'assignments':sum(counts.values()),'unique_total':len(counts),
          'per_pool_unique':{str(k):sorted(v) for k,v in sorted(unique.items())},
          'per_call':{str(k):v for k,v in sorted(calls.items())},
          'logical_tokens':{str(k):v for k,v in sorted(tokens.items())},
          'reuse':reuse(evs,workloads)}
 replay_out={}
 for name,evs in (('natural',natural),('generated',generated)):
  replay_out[name]={
   'all_streaming':{str(cap):{'persistent':replay(evs,inventory,cap,'persistent','all'),'reset':replay(evs,inventory,cap,'reset','all')} for cap in (2,4,8)},
   'decode':{str(cap):replay(evs,inventory,cap,'persistent','decode') for cap in (2,4,8)},
   'all_resident_decode':replay(evs,inventory,8,'persistent','decode'),
   'oracle_decode':{str(cap):oracle(evs,inventory,cap) for cap in (2,4,8)}}
 shapes=shape_probe(model,prompt_tokens(ds,all_rows[0]))
 stage('profile')
 prof_ref=profiler(model,prompt_tokens(ds,all_rows[0]),128,32,False)
 prof_fast=profiler(model,prompt_tokens(ds,all_rows[0]),128,32,True)
 model.disable_sparse_fast_decode()
 profile={'schema':'splot-t0072-expert-profile-v1','header':header,'workloads':workloads,
          'natural':agg(natural),'generated':agg(generated),'replay':replay_out,'shapes':shapes,
          'profiler':{'reference':prof_ref,'fast':prof_fast,
                      'reference_minus_fast_cuda_us':prof_ref['device_time_total_us']-prof_fast['device_time_total_us']},
          'dispatch_stats_after_fast':model.sparse_fast_decode_stats(),
          'trace_validation':valid,'raw_trace_sha256':sha(raw),'raw_trace_bytes':raw.stat().st_size,
          'expert_bytes':one,'shared_bytes':shared,'router_bytes':router,'non_expert_bytes':header['non_expert_bytes'],
          'test_blocks_read':False}
 write(out/'expert_profile.json',profile)
 sh={'schema':'splot.expert-residency.v1','checkpoint_sha256':EXPECTED,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'synthetic':True,'expert_inventory':inventory,'shared_bytes':shared,'router_bytes':router,'non_expert_bytes':header['non_expert_bytes'],'workload_id':'synthetic-fixture','expected_event_count':2}
 se=[{'seq':0,'request':0,'phase':'prefill','pool':0,'depth':1,'assignments':[[0,1],[1,2]],'logical_tokens':2},{'seq':1,'request':0,'phase':'decode','pool':0,'depth':2,'assignments':[[0,1]],'logical_tokens':1}]
 sp=out/'synthetic-trace.jsonl';sp.write_text(json.dumps(sh,sort_keys=True)+'\n'+''.join(json.dumps(e,sort_keys=True)+'\n' for e in se));sv=validate(sh,se,sp)
 write(out/'trace_validation.json',{'actual':valid,'synthetic':sv,'contract':'splot.expert-residency.v1'})
 if hb:hb.stop();stage('done')
 print(json.dumps({'events':len(events),'natural':profile['natural'],'generated':profile['generated'],
                   'replay':replay_out,'shapes':shapes,
                   'profiler':{'reference':{k:prof_ref[k] for k in ('wall_seconds','device_time_total_us','nonzero_calls','cuda_sync_calls')},'fast':{k:prof_fast[k] for k in ('wall_seconds','device_time_total_us','nonzero_calls','cuda_sync_calls')}},
                   'trace_validation':valid},indent=2,default=str)[:14000])
if __name__=='__main__':main()
