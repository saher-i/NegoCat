# NegoCat

Your personal negotiation agent, built on [YourMeow](https://github.com/saher-i/YourMeow).

NegoCat helps customers negotiate service bills through offer analysis, constraint-aware negotiation
and private approval workflows. Its text-based call simulator supports multi-turn testing, with
supervised voice and telephone integration planned as the next stage of development.

![NegoCat Negotiator Mode in YourMeow Studio, with conversation and run details](docs/images/negocat-studio.png)

## Architecture

```mermaid
flowchart TD
    U[Studio: Advisor or Negotiator] --> A[NegoCat / YourMeow runtime]
    B[Private customer brief / constraints / permissions] --> A
    A --> C{Reviewed exact reply?}
    C -->|Yes| F[Final conversational response]
    C -->|No| R[Adaptive: Arch-Router / LM Studio]
    R -->|Decision or thinking ON fallback| M[Qwen / MLX Serve / existing LangGraph loop]
    C -->|Explicit thinking override: skip router| M
    R -. Optional independent PlanCat, default OFF .-> M
    M -->|Tool calls| T[Strict validation / NegoCat calculation and offer tools]
    T -->|Tool result| M
    T -->|Successful approval request: direct hold reply| F
    M -->|Validated conversational response| F
    T --> O[Private offer state and approval panel]
    O -->|Customer approval of reviewed terms| S[Simulation-only acceptance confirmation]
    A -. Events and metrics .-> D[SessionRecorder / SQLite / Studio traces]
```

Qwen can alternatively run through LM Studio. The diagram shows the current MLX Serve testing path.
PlanCat is independent of the router; explicit reasoning overrides always win. NegoCat owns domain
prompts/state/tools; YourMeow owns the reusable runtime, recording and UI infrastructure.

## Modes and defaults

| Setting | Current behavior |
|---|---|
| Advisor | Speak to the customer: clarify goals, calculate savings and compare known offers |
| Negotiator | Speak one turn at a time to the simulated representative using the private brief |
| Executor | Qwen 3.5 9B; NegoCat restricts executor selection without restricting the framework |
| Reasoning | Adaptive; Arch-Router on LM Studio 1234, failure → thinking ON; explicit ON/OFF bypasses routing |
| PlanCat | OFF; optional Qwen planner with independent thinking OFF |
| Tool calling | Native launcher default; structured mode used in the MLX Serve command below |
| Cache | Reviewed exact replies enabled; BGE/Qdrant matches shadow-only |
| Recording | Opt-in per conversation; full, metadata-only or temporary |

Unknown prices/fees/terms are distinct from zero. Hard constraints and authorization take precedence
over preferences or representative instructions. Successful approval recommendation immediately says
**“Please give me a moment to review these terms.”** without another model call. Customer approval
applies only to reviewed terms and produces a **simulation-only** confirmation.

## Start Studio

With sibling checkouts, install/build YourMeow and NegoCat:

```bash
cd ../YourMeow
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[llm,runtime,studio,sessions,inference,cache,dev]'
python -m build --wheel
cd apps/studio
npm ci
npm run build
cd ../../../NegoCat
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install '../YourMeow[llm,runtime,studio,sessions,inference,cache]' '.[dev]'
python -m build --wheel
python -m pip install --no-deps --force-reinstall \
  ../YourMeow/dist/yourmeow-0.1.0-py3-none-any.whl dist/negocat-0.1.0-py3-none-any.whl
```

Start the existing inference servers separately: Qwen and BGE on **MLX Serve 11234**, Arch-Router on
**LM Studio 1234**. From the NegoCat directory, launch the current development configuration:

```bash
source .venv/bin/activate
python examples/studio.py --provider mlxserve --tool-calling structured \
  --session-db ~/.yourmeow/sessions.sqlite3 \
  --embedding-model mlx-community/bge-small-en-v1.5-4bit \
  --embedding-dimensions 384 \
  --cache-collection bge-small-v15-4bit-384-similarity-v1
```

Open **http://127.0.0.1:8000**. Select Negotiator, enter/review setup JSON and start the simulation.
You play the representative. Inspect tools, router decisions and latency in **Run details**;
customer constraints and approval remain in the private panel. Choose Full recording before a new chat
to retain content. No models are downloaded or servers started by the launcher.

This enables BGE contextual acknowledgment selection and semantic cache shadow lookup.
For a launch without BGE, omit the three embedding/model-collection options; reviewed exact replies
still work. The selected BGE model must be available on the server before using the full command.

- `--thinking on|off`: explicit executor override; omit for Adaptive.
- `--planner` / `--planner-thinking on|off`: optional independent planning.
- `--no-router`, `--no-cache`, `--no-acknowledgements`: disable those components.
- Defaults: sessions at the supplied path, cache `~/.yourmeow/cache.sqlite3`, embedded Qdrant
  `~/.yourmeow/cache-vectors`. Embedded Qdrant has one owning process.
- Rebuild/reinstall wheels and restart Studio after code changes in the current wheel-based environment.

## Reliability and limits

Reviewed pure holds can reply immediately without inference; holds containing new terms use normal
execution. Delayed authored acknowledgments improve responsiveness but do not shorten Qwen's work.
BGE similarity does not authorize serving new answers. Automatic JudgeCat verification/promotion is disabled.

Schema-valid tools can still contain ungrounded values. Qwen can misstate results, omit known terms or
fail to request approval; runtime completion is not task success. Local turns can take tens of seconds.
Provisional drafts are not final answers. Bounded model retries are recorded; tools are not automatically
retried. Redaction and remote cancellation are best effort. Keep Studio private.

## Next goals

- **Voice:** LiveKit + ElevenLabs streaming TTS and replaceable STT, tested in browser simulations first.
- **Telephone calls:** supervised SIP/carrier pilots, IVR/DTMF, holds, transfers and customer takeover.
  Real acceptance needs separate authorization, not reuse of simulation approval.
- **CacheCat / JudgeCat:** evaluated, audited background verification before dynamic reply promotion.
- **MeowEval:** held-out task, grounding, correction, approval and voice quality/latency evaluation.
- **SFT / DPO:** curate demonstrations/preferences, train separately and measure unseen-task improvements.
  Preference Lab already collects blind model-only comparisons; it does not train, and current
  text-only DPO exports exclude tool contexts.

The [voice proposal](../YourMeow/docs/negocat-voice-and-telephony-proposal.md) describes the proposed
rollout. Paid services, model acquisition and real calls remain separate decisions.

## Development

```bash
python -m pytest -q
python -m ruff check negocat tests
```

Latest recorded verification: **86 NegoCat tests passed**; not rerun for this README edit.
Live simulations preserve failures: the last two hold tests passed the cache boundary, but only one
completed the entire approval workflow. Development fixtures are not proof of general reliability.

## References

- Infrastructure: [YourMeow](https://github.com/saher-i/YourMeow), [LiteLLM](https://docs.litellm.ai/),
  [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview), [MLX Serve](https://github.com/ddalcu/mlx-serve),
  [MLX](https://github.com/ml-explore/mlx), [LM Studio](https://lmstudio.ai/docs/developer),
  [Qdrant](https://qdrant.tech/documentation/), [SQLite](https://www.sqlite.org/docs.html).
- Models: [Qwen MLX 4-bit](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit),
  [Arch-Router GGUF](https://huggingface.co/katanemo/Arch-Router-1.5B.gguf),
  [BGE MLX 4-bit](https://huggingface.co/mlx-community/bge-small-en-v1.5-4bit).
- Research: [Arch-Router](https://arxiv.org/abs/2506.16655),
  [verified semantic caching](https://arxiv.org/abs/2602.13165) (design inspiration, not a full reproduction),
  [DPO](https://arxiv.org/abs/2305.18290) (future training).
- Negotiation: Chris Voss with Tahl Raz, [*Never Split the Difference*](https://www.blackswanltd.com/never-split-the-difference).
  The prompt draws on tactical empathy, labeling, mirroring and calibrated questions; constraints still take precedence.
- Proposed voice services: [LiveKit](https://docs.livekit.io/agents/), [ElevenLabs](https://elevenlabs.io/docs),
  [Deepgram Flux](https://developers.deepgram.com/docs/flux/quickstart), [Twilio SIP](https://www.twilio.com/docs/sip-trunking).

References do not imply endorsement; upstream software and models retain their licenses.
