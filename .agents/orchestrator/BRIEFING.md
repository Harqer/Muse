# BRIEFING — 2026-07-04T20:15:34Z

## Mission
Audit the Ray codebase (examples 1-12) for audio learning compatibility with Gemma 4, Muon optimizer, and bfloat16 precision, and verify datasets using HF CLI.

## 🔒 My Identity
- Archetype: orchestrator
- Roles: orchestrator, user_liaison, human_reporter, successor
- Working directory: /home/shaolin/Muse/.agents/orchestrator
- Original parent: parent
- Original parent conversation ID: 30760019-ca49-400a-8d94-4133044a2e96

## 🔒 My Workflow
- **Pattern**: Project Pattern
- **Scope document**: /home/shaolin/Muse/.agents/orchestrator/PROJECT.md
1. **Decompose**: Decompose the audit task into milestones (Initial Investigation, Notebook/Codebase Audit, HF Dataset Verification, Report Synthesis).
2. **Dispatch & Execute**:
   - **Delegate (sub-orchestrator)**: When an item is too large, spawn a sub-orchestrator.
   - **Direct (iteration loop)**: Spawn Explorer for investigation, Worker for fixing, Reviewer/Challenger/Auditor for verification.
3. **On failure** (in this order):
   - Retry: nudge stuck agent or re-send task
   - Replace: spawn fresh agent with partial progress
   - Skip: proceed without (only if non-critical)
   - Redistribute: split stuck agent's remaining work
   - Redesign: re-partition decomposition
   - Escalate: report to parent (sub-orchestrators only, last resort)
4. **Succession**: Self-succeed at 16 spawns, write handoff.md, spawn successor.
- **Work items**:
  1. Initial Investigation [done]
  2. Notebook/Codebase Audit [done]
  3. HuggingFace Dataset Verification [done]
  4. Synthesis and Reporting [done]
- **Current phase**: 4
- **Current focus**: Synthesis and Reporting

## 🔒 Key Constraints
- NEVER write, modify, or create source code files directly.
- NEVER run build/test commands yourself — require workers to do so.
- You MAY use file-editing tools ONLY for metadata/state files (.md) in your .agents/ folder.
- All code layouts must conform to PROJECT.md.
- Under integrity mode: demo.

## Current Parent
- Conversation ID: 30760019-ca49-400a-8d94-4133044a2e96
- Updated: 2026-07-04T20:30:10Z

## Key Decisions Made
- Cancelled heartbeat cron upon task completion.

## Team Roster
| Agent | Type | Work Item | Status | Conv ID |
|-------|------|-----------|--------|---------|
| 38eb1ee0-ec2a-444c-b78a-92a27cc2eed1 | teamwork_preview_explorer | Audit Ray examples and src files, check music.pdf and HF datasets | completed | 38eb1ee0-ec2a-444c-b78a-92a27cc2eed1 |

## Succession Status
- Succession required: no
- Spawn count: 1 / 16
- Pending subagents: none
- Predecessor: none
- Successor: not yet spawned

## Active Timers
- Heartbeat cron: none
- Safety timer: none

## Artifact Index
- /home/shaolin/Muse/.agents/orchestrator/ORIGINAL_REQUEST.md — Verbatim user request
- /home/shaolin/Muse/.agents/orchestrator/PROJECT.md — Global index, architecture, milestones
- /home/shaolin/Muse/ray_audio_audit_report.md — Final audit report
