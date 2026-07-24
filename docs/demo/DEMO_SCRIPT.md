# Three-minute Demo Script

The rendered video is `metaware_demo.mp4` (nine evidence-backed slides, 20 seconds each, 1920×1080). It is deliberately silent with on-screen narration so it can be reviewed without audio; a presenter can use the notes below as voice-over.

| Time | Narration |
| --- | --- |
| 00:00 | This is a non-medical family-support agent built around verifiable system boundaries, not a claim of counseling efficacy. |
| 00:20 | User content, documents, and model output are untrusted. Risk fusion can bypass generation; policy owns execution. |
| 00:40 | Checkpoints, approval interrupts, idempotency, and bounded retries make the agent recoverable and inspectable. |
| 01:00 | The deterministic 37-case red team passed its frozen gates, but this is engineering evidence, not clinical validation. |
| 01:20 | SFT learned protocol, DPO refined preferences and tool choice, and GRPO improved observable state success and recovery. |
| 01:40 | RAG supplies sourced evidence; Memory stores only approved, owner-scoped, expiring state with verified deletion. |
| 02:00 | Rejected DPO/GRPO runs and a leaked thinking tag became explicit regression gates. |
| 02:20 | The exact LoRA ran behind real vLLM and a true-streaming FastAPI Provider on an RTX 4090. |
| 02:40 | Fifteen audited claims link to evidence. Human/professional review, clinical validation, and load capacity are not claimed. |

Re-render with:

```bash
.venv/bin/python scripts/render_demo_video.py
```
