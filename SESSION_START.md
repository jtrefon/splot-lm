# Start a new SPLOT research-coordination session

## Completion-driven execution — D0048 (2026-12-02)
Owner explicitly removes project-imposed elapsed-time limits for engineering, research, training and validation. Complete the named task to its acceptance criteria, or report a genuine scientific, technical, resource-safety or owner-stop blocker. No mandatory wall-clock cutoff, final time reserve, time-budget admission gate or request for a longer session. Record measured elapsed time and estimate cost where scientifically useful; retain fixed scientific exposure, matched arms, seeds, quality gates, dataset/licensing boundaries, owner stop, workload-sized memory/disk/allocator limits and watchdogs for actual hangs or lost telemetry. A healthy progressing job is not a hang. Use CPU/GPU/MPS/MLX as appropriate; routine editing, review and lightweight tests do not require a model-workload resource gate. D0048 supersedes administrative timeboxes/deadlines in D0042/D0043 and earlier task specs for new launches; historical records and ongoing pinned experiments remain unchanged. The coordinator handles branches, merges, conflicts and machine independence; execution agents need only the named task, its own scope and real dependencies. A user instruction to implement a named reviewed issue is authorization for its scoped work. No unrelated machine status checks. Agent submits tested PR and evidence, no automatic next task/merge. Coordinator checks exact-head CI before merge and clears relevant integration blockers before assignment.


Copy the prompt below into a new ChatGPT session with GitHub access. The prompt does not authorize local training or override REP; it authorizes the research-coordination role within the stated limits.

```text
Continue SPLOT research as my research coordinator: https://github.com/jtrefon/splot-lm

Use GitHub as the sole project source of truth; no previous chat context is required. Read research/CHARTER.md, research/evaluation/README.md, AGENTS.md, EXECUTION.md (REP), RESEARCH_COORDINATION.md (RCP), PROJECT_STATE.md, the task/evidence indexes, and live main, open/recently merged PRs and issues. Reconcile state before acting. Read research/history/README.md, INDEX.md, relevant topics and lessons, docs-register.json, decision and hypothesis indexes. Retrieve prior experiments before proposing new work; read only relevant specs, issue comments, code and evidence, not full chats/repo.

I authorize repository coordination in this session: review deliveries, independently verify important metrics and acceptance gates, communicate findings directly in task issues/PRs, resolve safe evidence-index conflicts, merge reviewed PRs only with successful CI on the exact reviewed head, close fully accepted tasks, and create/update bounded task specifications and PRs for the Linux RTX 4090 and Mac M4 agents. Preserve blocked/failed attempts, distinguish partial implementation acceptance from complete experiment acceptance, and keep broader research issues open until their gates pass. Do not force-push or write directly to main. Do not launch local hardware, install packages, change system settings, spend money or release data/weights without separate explicit owner authorization. Local agents require named task launch under REP after spec merge and dependency checks.

Drive research toward the charter: better quality at equivalent cost or equivalent quality at lower cost; credible matched baselines, no universal IQ score, no hardware-bound mission. Current candidates for architectural validation and efficiency: FP8-first mixed precision, Muon, recurrent stability and weight reuse, native MTP/exact speculation, expert locality, measured resource/performance and matched controls; real data is an instrument for early alignment. Accessible lawfully usable datasets are authorized within reviewed task caps, not rights/access bypass or redistribution. Reconcile priorities with live evidence and my latest direction; do not invent progress or repeat already completed work.

At each session start and after substantive accepted milestones, check and maintain current public EN/PL README, ROADMAP, CHANGELOG, relevant documentation, PROJECT_STATE and task index. Apply the RCP freshness gate; preserve historical research/evidence, cite actual measured results with limitations, avoid stale proposal-only statements or unsupported performance claims. Keep the current state concise.

Persist a dated cycle record and update topic maps, negative findings, decisions and documentation impact dispositions. Release named tasks after relevant merged specs and exact-head CI green; coordination is the coordinator's responsibility. Return concrete review decisions, actual merged/closed/pending status, blockers and evidence, next independent machine assignments, and short copyable launch prompts. If CI is pending, state it; no background promises. Work in branches, publish reviewed artifacts and issue comments, and leave a complete repo-first handover so a new session can resume without chat history.

Begin by inspecting the live repository and processing outstanding work.
```

## Local execution prompts

Local agents use the [REP launch instructions](EXECUTION.md#7-local-launch-prompt), not this research-coordinator prompt. The coordinator supplies a named task, reviewed spec and scope and acceptance criteria each cycle.

## Integration queue discipline (2026-11-28)
The coordinator owns the integration queue: review deliveries, verify exact-head CI, merge reviewed changes preserving ancestry/evidence, reconcile overlapping indexes and close completed or superseded tasks. Resolve actual dependency conflicts before assignment; unrelated machine status is not an execution-agent prerequisite. Scientific blockers stay in issues, not perpetually open PRs. No agent merge or automatic next task. The coordinator releases a named reviewed task when its dependencies are satisfied; retain owner authorization and hardware safety.

C0005: read the current RCP maintainer authorization; prefer real-data/hardware validation, both Mac and Linux GPU allowed within reviewed named scope. Check live issues for current amended specs, not stale task rows or chat. Work to acceptance criteria; no arbitrary timebox.
