# REP task specifications
Read [AGENTS.md](../../AGENTS.md) and [EXECUTION.md](../../EXECUTION.md). Snapshot 2026-12-13; live issues and PRs are authoritative. Reviewed merged spec plus explicit local owner launch required. No automatic next tasks. [Evidence](../results/INDEX.md) · [Template](TEMPLATE.md).

| Task | Specification | Issue | Status |
|---|---|---|---|
| T0001 | [GPU validation](T0001-gpu-validation.md) | [#27](https://github.com/jtrefon/splot-lm/issues/27) | Closed |
| T0002 | [Nano CUDA](T0002-nano-cuda.md) | [#28](https://github.com/jtrefon/splot-lm/issues/28) | Closed |
| T0003 | [Nano epoch](T0003-nano-epoch.md) | [#35](https://github.com/jtrefon/splot-lm/issues/35) | Closed |
| T0004 | [Mac corpus](T0004-mac-corpus-reference.md) | [#38](https://github.com/jtrefon/splot-lm/issues/38) | Closed |
| T0005 | [BF16 harness](T0005-bf16-harness.md) | [#40](https://github.com/jtrefon/splot-lm/issues/40) | Closed |
| T0006 | [Muon hybrid](T0006-muon-hybrid.md) | [#48](https://github.com/jtrefon/splot-lm/issues/48) | Closed |
| T0007 | [Native FP8 probe](T0007-native-fp8-probe.md) | [#51](https://github.com/jtrefon/splot-lm/issues/51) | Closed |
| T0008 | [Byte BPE](T0008-byte-bpe-oracle.md) | [#52](https://github.com/jtrefon/splot-lm/issues/52) | Closed |
| T0009 | [Native FP8 autograd](T0009-fp8-autograd.md) | [#56](https://github.com/jtrefon/splot-lm/issues/56) | Closed |
| T0010 | [Tokenized shards](T0010-tokenized-shards.md) | [#60](https://github.com/jtrefon/splot-lm/issues/60) | Closed |
| T0011 | [FP8 + Muon](T0011-fp8-muon.md) | [#62](https://github.com/jtrefon/splot-lm/issues/62) | Closed |
| T0012 | [Contiguous context](T0012-contiguous-context.md) | [#66](https://github.com/jtrefon/splot-lm/issues/66) | Closed |
| T0013 | [Source qualification](T0013-corpus-qualification.md) | [#67](https://github.com/jtrefon/splot-lm/issues/67) | Closed |
| T0014 | [Verified ingestion](T0014-dataset-ingestion.md) | [#71](https://github.com/jtrefon/splot-lm/issues/71) | Closed |
| T0015 | [Production tokenizer](T0015-production-tokenizer.md) | [#72](https://github.com/jtrefon/splot-lm/issues/72) | Closed |
| T0016 | [Real bilingual corpus](T0016-real-corpus.md) | [#76](https://github.com/jtrefon/splot-lm/issues/76) | Closed |
| T0017 | [FP8 reuse and pilot](T0017-fp8-weight-reuse-pilot.md) | [#77](https://github.com/jtrefon/splot-lm/issues/77) | Closed; #92 merged, bounded feasibility accepted with documented procedural deviations |
| T0018 | [MTP observability](T0018-mtp-observability.md) | [#81](https://github.com/jtrefon/splot-lm/issues/81) | Closed; attempt-002 accepted (#91); attempt-001 review-rejected |
| T0019 | [Matched baseline design](T0019-baseline-design.md) | [#89](https://github.com/jtrefon/splot-lm/issues/89) | Closed; attempt-002 design accepted, attempt-001 partial |
| T0020 | [CUDA cost baseline](T0020-cuda-cost-baseline.md) | [#90](https://github.com/jtrefon/splot-lm/issues/90) | Closed; 12/12 paired cases accepted (descriptive) |
| T0021 | [Dense NTP harness](T0021-dense-ntp-harness.md) | [#97](https://github.com/jtrefon/splot-lm/issues/97) | Closed; scoped implementation accepted, actual-vocab compatibility transferred to T0023 |
| T0022 | [Backward attribution](T0022-backward-attribution.md) | [#98](https://github.com/jtrefon/splot-lm/issues/98) | Closed; four exactness-qualified cases, module attribution unassigned |
| T0023 | [Actual-vocabulary pilot](T0023-actual-vocab-pilot.md) / [continuation](T0023-continuation.md) | [#101](https://github.com/jtrefon/splot-lm/issues/101) | Closed; attempt-003 accepted, two failed REP records preserved |
| T0024 | [Chunked GDN feasibility](T0024-gdn-chunk-feasibility.md) | [#102](https://github.com/jtrefon/splot-lm/issues/102) | Closed; component evidence and T0025 reset/tail prerequisite accepted |
| T0025 | [Opt-in chunk64 GDN](T0025-gdn-opt-in.md) | [#105](https://github.com/jtrefon/splot-lm/issues/105) | Closed; negative full-model qualification, candidate source excluded |
| T0026 | [Matched evaluation protocol](T0026-matched-evaluation-protocol.md) | [#108](https://github.com/jtrefon/splot-lm/issues/108) | Closed; prospective draft accepted with review corrections, no preregistration |
| T0027 | [Matched NTP pilot](T0027-matched-ntp-pilot.md) | [#109](https://github.com/jtrefon/splot-lm/issues/109) | Closed; 9/9 descriptive reference runs accepted |
| T0028 | [Byte-auditable v2](T0028-byte-auditable-v2.md) | [#112](https://github.com/jtrefon/splot-lm/issues/112) | Closed; standalone synthetic prototype accepted, hardening before production |
| T0029 | [GDN localization](T0029-gdn-localization.md) | [#113](https://github.com/jtrefon/splot-lm/issues/113) | Closed; exact reproduction and bounded forward diagnostic, no adoption |
| T0030 | [V2 coverage and producer](T0030-v2-coverage-producer.md) | [#116](https://github.com/jtrefon/splot-lm/issues/116) | Closed; synthetic hardening and deterministic producer accepted, streaming required |
| T0031 | [GDN matched precision](T0031-gdn-matched-precision.md) | [#117](https://github.com/jtrefon/splot-lm/issues/117) | Closed; FP32 feasibility accepted, P1/P2 rejected |
| T0032 | [Streaming corpus](T0032-streaming-corpus.md) | [#120](https://github.com/jtrefon/splot-lm/issues/120) | Closed; scoped synthetic scale accepted; streaming gaps remain |
| T0033 | [FP32 chunk64 opt-in](T0033-fp32-chunk64-opt-in.md) | [#121](https://github.com/jtrefon/splot-lm/issues/121) | Closed; FP32 opt-in accepted, scan default retained |
| T0034 | [Streaming completion](T0034-streaming-completion.md) | [#124](https://github.com/jtrefon/splot-lm/issues/124) | Reader/auditor and registry accepted; producer preallocation corrected in T0036; Closed #124 |
| T0035 | [Matched FP32 learning](T0035-fp32-matched-learning.md) | [#125](https://github.com/jtrefon/splot-lm/issues/125) | Closed; 9/9 descriptive real-data FP32 pilot accepted |
| T0036 | [Real streaming corpus](T0036-real-stream.md) | [#129](https://github.com/jtrefon/splot-lm/issues/129) | Closed/superseded → #8/#10; historical partial |
| T0037 | [Expert W4A32 QAT](T0037-expert-qat.md) | [#130](https://github.com/jtrefon/splot-lm/issues/130) | Original attempt partial; continuation T0039 qualifies,  #130 closed |
| T0038 | [Stream training adapter](T0038-stream-training-adapter.md) | [#135](https://github.com/jtrefon/splot-lm/issues/135) | Closed/superseded → #8/#10; rights blocked |
| T0039 | [QAT strict format and schedule](T0039-qat-schedule.md) | [#136](https://github.com/jtrefon/splot-lm/issues/136) | Accepted synthetic qualification; #136 closed |
| T0040 | [Corpus rights and preflight](T0040-corpus-rights.md) | [#140](https://github.com/jtrefon/splot-lm/issues/140) | Closed/superseded → #8; rights partial |
| T0041 | [Stream QAT CLI](T0041-stream-qat-cli.md) | [#141](https://github.com/jtrefon/splot-lm/issues/141) | Accepted synthetic qualification; Closed #141 |
| T0042 | [Polish edition rights](T0042-polish-edition-rights.md) | [#145](https://github.com/jtrefon/splot-lm/issues/145) | Closed/superseded → #8; rights partial |
| T0043 | [Real QAT pilot](T0043-real-qat-pilot.md) | [#146](https://github.com/jtrefon/splot-lm/issues/146) | Accepted exploratory learning; Closed #146 |
| T0044 | [Open corpus and MPS readiness](T0044-rights-stream-readiness.md) | [#150](https://github.com/jtrefon/splot-lm/issues/150) | Partial; real learning accepted, reproducibility T0046 |
| T0045 | [Trained expert locality and CUDA measurement](T0045-trained-expert-locality.md) | [#151](https://github.com/jtrefon/splot-lm/issues/151) | Closed/superseded → #6; blocked |
| T0046 | [PPC scale and MPS matched learning](T0046-ppc-scale-mps.md) | [#156](https://github.com/jtrefon/splot-lm/issues/156) | Closed/superseded → #8/#6; partial |
| T0047 | [Locality recovery and hardware](T0047-locality-recovery.md) | [#157](https://github.com/jtrefon/splot-lm/issues/157) | Closed/superseded → #6; partial |
| T0048 | [MPS performance pathology](T0048-mps-pathology.md) | [#161](https://github.com/jtrefon/splot-lm/issues/161) | Closed/superseded → #196/#6/#197; partial |
| T0049 | [Bilingual reservoir and tokenizer](T0049-bilingual-reservoir.md) | [#166](https://github.com/jtrefon/splot-lm/issues/166) | Closed/superseded → #8; quarantined |
| T0050 | [Scalable pretraining stream](T0050-pretraining-stream.md) | [#167](https://github.com/jtrefon/splot-lm/issues/167) | Closed/superseded → #8/#10; partial |
| T0051 | [Polish corpus](T0051-polish-corpus-recovery.md) | [#171](https://github.com/jtrefon/splot-lm/issues/171) | Closed/superseded → #8; quarantined/partial |
| T0052 | [Stream sparse CUDA](T0052-stream-sparse-cuda.md) | [#172](https://github.com/jtrefon/splot-lm/issues/172) | Closed/superseded → #10/#6/#197; partial |
| T0053 | [Domain holdouts and provenance](T0053-domain-holdouts.md) | [#176](https://github.com/jtrefon/splot-lm/issues/176) | Closed/superseded → #8; partial |
| T0054 | [GDN cost and corpus bridge](T0054-gdn-corpus-bridge.md) | [#177](https://github.com/jtrefon/splot-lm/issues/177) | Closed/superseded → #10/#197; partial |
| T0055 | [Same-byte tokenizer learning](T0055-same-byte-tokenizer-learning.md) | [#181](https://github.com/jtrefon/splot-lm/issues/181) | Closed/superseded → #8/#196; incomplete comparison |
| T0056 | [Independent corpus and conditional 10M](T0056-independent-corpus-10m.md) | [#182](https://github.com/jtrefon/splot-lm/issues/182) | Closed/superseded → #8/#10; descriptive 10M |
| T0057 | [Targeted corpus expansion](T0057-corpus-expansion-100m.md) | [#186](https://github.com/jtrefon/splot-lm/issues/186) | Closed/superseded → #8; provisional volume |
| T0058 | [Replication and expert specialization](T0058-replication-expert-specialization.md) | [#187](https://github.com/jtrefon/splot-lm/issues/187) | Closed/superseded → #6/#10; strict replication blocked |
| T0059 | [Reservoir closure and tokenizer learning](T0059-reservoir-closure-tokenizer-learning.md) | [#191](https://github.com/jtrefon/splot-lm/issues/191) | Closed/superseded → #196/#8; incident and incomplete comparison |
| T0060 | [Fresh 9M specialization](T0060-fresh-9m-specialization.md) | [#192](https://github.com/jtrefon/splot-lm/issues/192) | Closed/superseded → #10/#6/#197; descriptive three-seed |
| T0061 | [Shared-host safety and CPU-only recovery](T0061-corpus-safety-recovery.md) | [#196](https://github.com/jtrefon/splot-lm/issues/196) | Closed/superseded → #201/#206; CPU prototype |
| T0062 | [Architecture-first sparse training efficiency](T0062-measured-quality-cost.md) | [#197](https://github.com/jtrefon/splot-lm/issues/197) | Closed/completed scoped speed gate → #202/#207 |
| T0063 | [Supervisor and MPS/MTP preparation](T0063-supervisor-mtp-preparation.md) | [#201](https://github.com/jtrefon/splot-lm/issues/201) | Closed/superseded → #206/#10; CPU/mock supervisor |
| T0064 | [GDN graph integration](T0064-gdn-graph-integration.md) | [#202](https://github.com/jtrefon/splot-lm/issues/202) | Closed/completed scoped graph speed result → #207/#10 |
| T0065 | [Supervised MPS return](T0065-supervised-mps-return.md) | [#206](https://github.com/jtrefon/splot-lm/issues/206) | Closed/superseded → #10/#211; live MPS blocked |
| T0066 | [Native MTP learning and inference](T0066-native-mtp-learning.md) | [#207](https://github.com/jtrefon/splot-lm/issues/207) | Closed/completed scoped A2 learning/exact inference, speed goal negative → #212 |
| T0067 | [Bounded data pipeline](T0067-bounded-data-pipeline.md) | [#211](https://github.com/jtrefon/splot-lm/issues/211) | Closed/superseded → #216/#10/#8; isolated prototypes |
| T0068 | [Native fast decode](T0068-native-fast-decode.md) | [#212](https://github.com/jtrefon/splot-lm/issues/212) | Closed/superseded → #217/#2; original cache gate failed |
| T0069 | [Transactional v4 input](T0069-transactional-v4-input.md) | [#216](https://github.com/jtrefon/splot-lm/issues/216) | Closed/completed scoped metrics/reader components; residual #10/#8 |
| T0070 | [Shared recurrent transaction](T0070-shared-recurrent-transaction.md) | [#217](https://github.com/jtrefon/splot-lm/issues/217) | Closed/completed scoped measured joint decode; residual #2/#85/#10 |
| T0071 | [Expert residency trace/replay](T0071-expert-residency-replay.md) | [#221](https://github.com/jtrefon/splot-lm/issues/221) | Closed/completed synthetic tooling; residual #6 |
| T0072 | [Sparse decode locality](T0072-sparse-decode-locality.md) | [#222](https://github.com/jtrefon/splot-lm/issues/222) | Closed/completed scoped measured B1/T1; residual #6/#10/#85 |
| T0073 | [Daytime recurrent reinjection](T0073-daytime-amendment.md) | [#226](https://github.com/jtrefon/splot-lm/issues/226) | Completed negative; retain I0 after combined merge |
| T0074 | [Conditional n-gram reference](T0074-conditional-ngram-reference.md) | [#228](https://github.com/jtrefon/splot-lm/issues/228) | Closed/completed scoped reference; residual #231/#86 |
| T0075 | [Trainable conditional memory](T0075-trainable-conditional-memory.md) | [#231](https://github.com/jtrefon/splot-lm/issues/231) | Closed/completed scoped hosted CPU module; residual #234/#86 |
| T0076 | [Integrated conditional memory](T0076-integrated-memory-mps.md) | [#234](https://github.com/jtrefon/splot-lm/issues/234) | Scoped prototype; retire after combined merge; residual #237/#86 |
| T0077 | [Conditional memory closure](T0077-memory-closure.md) | [#237](https://github.com/jtrefon/splot-lm/issues/237) | Scoped partial; retire superseded after combined merge; residual #86/#10 |
| T0078 | [Exact IO-aware GQA](T0078-exact-attention.md) | [#241](https://github.com/jtrefon/splot-lm/issues/241) | Complete negative/failed gates; retire after integration; residual #85/#2/#10 |
| T0079 | [Trained recurrent KV replay](T0079-recurrent-kv-replay.md) | [#242](https://github.com/jtrefon/splot-lm/issues/242) | Partial reference; retire after integration; closure #247 |
| T0080 | [Stable delta mixer](T0080-stable-delta-mixer.md) | [#246](https://github.com/jtrefon/splot-lm/issues/246) | Scoped reference and actual tiny model, training qualification residual #265; retire after integration |
| T0081 | [Replay closure](T0081-replay-closure.md) | [#247](https://github.com/jtrefon/splot-lm/issues/247) | Partial disconnected bank; retire superseded after merge; residual #85/#87/#2 |
| T0082 | [Scale validity and corpus](T0082-scale-validity.md) | Scoped completed learning, partial corpus qualification; retire after integration, residual #257 | Linux independent; conditional named launch after combined green merge |
| T0083 | [Scale-aware evidence auditor](T0083-scale-evidence-auditor.md) | [#251](https://github.com/jtrefon/splot-lm/issues/251) | Closed/completed scoped synthetic auditor; actual evaluation residual #253 |
| T0084 | [Executable capability evaluation](T0084-executable-capability-evaluation.md) | [#253](https://github.com/jtrefon/splot-lm/issues/253) | Scoped v2/actual random-weight SPLOT adapter; production evaluation residual #260 |
| T0085 | [100M architecture frontier](T0085-100m-architecture-frontier.md) | [#257](https://github.com/jtrefon/splot-lm/issues/257) | Audit only; #259 merged, partial blocked, corpus residual #264 |
| T0086 | [Completion-driven recovery chain](T0086-recovery-chain.md) | [#260](https://github.com/jtrefon/splot-lm/issues/260) | Partial production adapter dev bridge; corpus residual #264, memory #86, adapter #89/#90; retire after integration |
| T0087 | [Original](T0087-qualified-corpus.md) / [acquisition](T0087-acquisition-continuation.md) / [admission closure](T0087-admission-closure.md) / [balanced growth and MTP](T0087-balanced-growth-and-anchored-mtp.md) / [production schedule](T0087-production-schedule-readiness.md) | [#264](https://github.com/jtrefon/splot-lm/issues/264) | /005 scoped complete 207M reservoir/100M executable; anchored practical gate negative; future growth #8, actual learning T0092 |
| T0088 | [Original](T0088-stable-delta-qualification.md) / [representative continuation](T0088-representative-qualification.md) | [#265](https://github.com/jtrefon/splot-lm/issues/265) | Scoped complete, retire after combined integration |
| T0089 | [Original](T0089-checkpoint-first-retests.md) / [clean recovery](T0089-clean-recovery.md) | [#268](https://github.com/jtrefon/splot-lm/issues/268) | Attempt-002 scoped complete; corpus residual #264, no adoption |
| T0090 | [Actual M0](T0090-actual-splot-memory.md) / [transaction/cost closure](T0090-transaction-cost-closure.md) / [Engram training readiness](T0090-engram-training-readiness.md) / [allocation control](T0090-engram-allocation-control.md) / [strict recovery and supervision](T0090-engram-strict-recovery.md) / [lightweight correctness](T0090-engram-lightweight-correctness.md) / [address identity](T0090-engram-address-identity.md) / [CUDA learning](T0090-engram-cuda-learning.md) | [#275](https://github.com/jtrefon/splot-lm/issues/275) | /004 preserved review-rejected; /005 blocked; /006 scoped lightweight accepted; /007 scoped synthetic accepted, actual vocabulary blocked; /008 [packed-row study](T0090-engram-packed-rows.md) (Mac, reviewed merged #297); /009 actual 100M exploratory scoped evidence accepted; 50M capability negative; /010 scoped address-stage CPU accepted; /011 three-seed confirmation delivered with negative primary/original/capability gates (no adoption); /012 merged scoped exact opt-in actual addressing #303; no full-model/device speed or adoption |
| T0091 | [Pass-specific routing](T0091-pass-specific-routing.md) | [#87](https://github.com/jtrefon/splot-lm/issues/87) | /001 scoped actual implementation and M0 compatibility; matched learning outstanding |
| T0092 | [First substantial 100M frontier](T0092-first-100m-learning-frontier.md) | [#85](https://github.com/jtrefon/splot-lm/issues/85) | /001 merged exploratory, single seed, no adoption |

| T0093 | [Attempt 001](T0093-ultralong-kv.md); [Attempt 002](T0093-attempt-002-ultralong-kv.md); [Attempt 003](T0093-attempt-003-footprint-precision.md); [Attempt 004](T0093-attempt-004-million-token-frontier.md); [Attempt 005](T0093-attempt-005-qualified-long-context.md) | [#304](https://github.com/jtrefon/splot-lm/issues/304) | /001–005 scoped merges; exact qualified frontier host-blocked, #304 open |
| T0094 | [Utility-adaptive retention](T0094-utility-adaptive-context-retention.md) | [#315](https://github.com/jtrefon/splot-lm/issues/315) | /001 engineering gate failed, learned question open |

C0045 historical next reviewed tasks (named launch only after combined green integration and zero PRs):
- [T0090/009 actual CUDA M0 learning frontier](T0090-engram-cuda-learning.md) — Linux #275/#86/#85.
- [T0090/010 bounded exact causal address cost](T0090-engram-address-cost.md) — Mac #275/#86/#10; separate immutable evidence directory.

C0046 historical reviewed tasks (only after exact combined green integration and direct zero open PRs):
- [T0090/011 independent CUDA confirmation](T0090-engram-confirmation.md) — Linux #85/#86/#275.
- [T0090/012 exact opt-in actual M0 addressing](T0090-engram-address-integration.md) — Mac #275/#86/#10.

Historical C0052 Mac assignment — [T0094/001](T0094-utility-adaptive-context-retention.md) #315; Linux /011 unchanged.

| Task | Specification | Issue | Status |
|---|---|---|---|
| T0095 | [Mature reference](T0095-mature-reference.md) | [#320](https://github.com/jtrefon/splot-lm/issues/320) | Linux running unchanged |
| T0096 | [Trained retention](T0096-trained-retention.md) | [#319](https://github.com/jtrefon/splot-lm/issues/319) | /001 merged scoped harness; learned blocked |
| T0097 | [Context curriculum](T0097-context-curriculum.md) | [#323](https://github.com/jtrefon/splot-lm/issues/323) | /001 merged scoped, learned not_run |
| T0098 | [Mac research workbench](T0098-mac-research-workbench.md) | [#326](https://github.com/jtrefon/splot-lm/issues/326) | /001 merged scoped, learned not_run |
| T0099 | [Mac trained instrument](T0099-mac-trained-instrument.md) | [#329](https://github.com/jtrefon/splot-lm/issues/329) | /001 merged partial, paused at 147.2M T512, #329 open |
| T0100 | [Paired context and depth](T0100-paired-context-depth.md) | [#332](https://github.com/jtrefon/splot-lm/issues/332) | Mac only /001 merged; completed diagnostic |
| T0101 | [Depth and routing](T0101-depth-routing-exit.md) | [#335](https://github.com/jtrefon/splot-lm/issues/335) | Mac only /004 merged; completed diagnostic |
| T0102 | [Recurrent cache catch-up](T0102-recurrent-cache-catchup.md) | [#338](https://github.com/jtrefon/splot-lm/issues/338) | Mac after green merge; 3 h |

| T0103 | [Irreversible depth transition](T0103-terminal-depth.md) | [#341](https://github.com/jtrefon/splot-lm/issues/341) | Mac /001 merged; negative promotion |

| T0104 | [Anchored A2 retest](T0104-anchored-a2-retest.md) | [#344](https://github.com/jtrefon/splot-lm/issues/344) | Mac /001 merged; D0038 failed |

| T0105 | [Partition-stable A2](T0105-partition-stable-a2.md) | [#347](https://github.com/jtrefon/splot-lm/issues/347) | Mac /001 merged; negative cost gate |

| T0106 | [Chained Mac efficiency](T0106-chained-mac-efficiency.md) | [#350](https://github.com/jtrefon/splot-lm/issues/350) | Mac /001 merged blocked; paused |

| T0107 | [Original](T0107-evaluator-safety.md) / [Attempt 002 repair](T0107-evaluator-safety-attempt-002.md) | [#353](https://github.com/jtrefon/splot-lm/issues/353) | /001 #355 review rejected and preserved; /002 #357 merged scoped; closed |

| T0108 | [Mature MTP trajectory workbench](T0108-mature-mtp-workbench.md) | [#358](https://github.com/jtrefon/splot-lm/issues/358) | Mac /001 #360 merged scoped partial; real adapter deferred |

| T0109 | [Integrated SPLOT scale-up](T0109-integrated-splot-scale.md) | [#361](https://github.com/jtrefon/splot-lm/issues/361) | Proposed Linux after T0095 handover; owner review required |
