# NegoCat

Your personal negotiation agent, built as an independent [YourMeow](../YourMeow/README.md) consumer.

NegoCat currently supports **bill-negotiation advice and text-based simulated calls**. It can analyze
known offers, calculate savings, negotiate one representative turn at a time and request private
customer approval. **It does not yet place telephone calls, process live speech or make real agreements.**

The next goal is supervised voice negotiation, followed by telephone integration. Evaluation and
future SFT/DPO experiments aim to improve reliability; no model training has been implemented.

## Current behavior

| Mode | Who NegoCat speaks to | Behavior |
|---|---|---|
| Advisor | Customer | Clarify goals, compare known offers, calculate savings and suggest strategies |
| Negotiator | Simulated provider representative | Speak in first person, negotiate progressively, track offers and preserve customer constraints |

Negotiator Mode uses a typed private brief with prices, hard limits, preferences, confirmed competing
offers and permissions. Unknown fees/terms remain unknown, distinct from zero. Representative statements
are source-attributed conversation data and cannot authorize changing customer constraints.

Offers are tracked with eligibility and status. A satisfactory confirmed offer can be submitted for
private customer review. Successful `recommend_for_customer_approval` immediately returns:

> Please give me a moment to review these terms.

This uses a trusted tool-supplied final reply, skipping an extra model synthesis call. Private approval
is tied to the reviewed terms, followed by a deterministic **simulation-only** acceptance confirmation.
Changed terms require fresh approval. No account change, cancellation or binding real acceptance occurs.

## Current development stack

| Component | Configuration |
|---|---|
| Executor | Qwen 3.5 9B; Studio restricts selection through NegoCat's consumer configuration |
| Tested local executor path | MLX Serve at `http://127.0.0.1:11234/v1`, model `lmstudio-community/Qwen3.5-9B-MLX-4bit` |
| Alternative executor path / launcher default | LM Studio at `http://127.0.0.1:1234/v1`, model `qwen/qwen3.5-9b` |
| Reasoning router | Arch-Router through LM Studio, model `arch-router-1.5b.gguf`; enabled |
| Executor reasoning | Adaptive by default; explicit Always ON/OFF bypasses routing |
| Routing failure | Thinking ON; no secondary router enabled by default |
| PlanCat | Disabled by default; optional Qwen planner with independent thinking OFF |
| Tool strategy | Native launcher default; use `--tool-calling structured` for the current MLX Serve testing path |
| CacheCat | Approved exact starter/hold replies enabled; semantic matches remain shadow-only |
| Delayed acknowledgments | Enabled in Negotiator Mode; contextual authored selection when BGE is configured |
| Optional embedder | `mlx-community/bge-small-en-v1.5-4bit` through MLX Serve, 384 dimensions |

Reasoning is fixed for the current request's model/tool loop, not shared across requests. If the router
is disabled and PlanCat is enabled, its valid recommendation can drive Adaptive reasoning. Planner
failure conservatively requests ON; explicit executor overrides win. With both disabled, the configured
executor thinking setting applies. No standalone Transformers classifier or Liquid router is active.

Qwen presets: temperature 0, 4,096 output tokens, 180-second backend request timeout, 90-second runtime
model-call timeout and 300-second overall execution limit. Bounded model-timeout/eligible empty-output
retry settings share a single retry budget; retries retain the call's thinking configuration and are
visible in traces. Tool side effects are not automatically retried. These are development settings,
not proof of acceptable phone-conversation latency.

## Start Studio

Use sibling checkouts named `YourMeow` and `NegoCat`. In the current development environment, local
wheels are installed because macOS repeatedly hid editable `.pth` files. Rebuild/reinstall after code
changes; do not add import-path workarounds.

For initial setup, install YourMeow's optional development stack in its environment and build assets:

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
```

Build/install the consumer and the local framework wheel in NegoCat's environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install '../YourMeow[llm,runtime,studio,sessions,inference,cache]' '.[dev]'
python -m build --wheel
python -m pip install --no-deps --force-reinstall \
  ../YourMeow/dist/yourmeow-0.1.0-py3-none-any.whl \
  dist/negocat-0.1.0-py3-none-any.whl
```

With your existing MLX Serve and LM Studio servers running and the exact model IDs available:

```bash
source .venv/bin/activate
python examples/studio.py --provider mlxserve --tool-calling structured \
  --session-db ~/.yourmeow/sessions.sqlite3
```

Open **http://127.0.0.1:8000**. Select Advisor or Negotiator. For Negotiator, paste/review the brief
JSON in Manual call simulation and start the session; incoming chat messages then represent the provider.
Neither launcher downloads models nor starts inference servers. Restart Studio after installing code updates.

Optional BGE/Qdrant shadow lookup and contextual acknowledgment selection:

```bash
python examples/studio.py --provider mlxserve --tool-calling structured \
  --session-db ~/.yourmeow/sessions.sqlite3 \
  --embedding-model mlx-community/bge-small-en-v1.5-4bit \
  --embedding-dimensions 384 \
  --cache-collection bge-small-v15-4bit-384-similarity-v1
```

The router remains on LM Studio 1234; Qwen and BGE use MLX Serve 11234. The embedding model must be
registered and support embeddings. GGUF Nomic was incompatible with the inspected MLX Serve build;
there is no silent embedding-model substitution. Use a fresh collection when changing embedding settings.

### Controls

- Omit `--thinking` for Adaptive; `--thinking on` / `--thinking off` explicitly override it.
- `--planner` enables PlanCat; `--planner-thinking on|off` changes planner thinking independently.
- `--no-router` disables the router; `--no-planner` leaves planning disabled.
- `--no-cache` disables response-cache lookup; `--no-acknowledgements` disables delayed filler.
- Studio exposes reasoning and optional planning controls for subsequent requests.
- `--mock` is an explicit offline echo path, not a realistic negotiation simulator.

CLI text chat and Python use remain available; see `examples/chat.py` and `negocat/agent.py`.
The framework stays model-agnostic: these model restrictions and defaults belong to NegoCat.

## What to inspect and where data lives

Choose **Full · saved locally** before creating a new chat to retain inspectable inputs, outputs and
state. Configuring a database does not automatically consent to full recording for every chat.
Metadata-only retains metrics without transcripts; temporary chats are not persisted.

| Data | Default location / inspection |
|---|---|
| Saved sessions, runs and preference records | `~/.yourmeow/sessions.sqlite3` when launched with the command above |
| Reviewed reply cache | `~/.yourmeow/cache.sqlite3` |
| Embedded Qdrant index | `~/.yourmeow/cache-vectors` (one owning process); optional local Qdrant server via `--qdrant-url` |
| Model inputs, schemas, tool correlations and timing | Studio **Run details**, subject to recording policy |
| Representative-facing turns | Chat, separate from private brief/offer/approval panel |

Replay and historical inspection do not rerun tools. Raw audio is not recorded because voice is not
implemented. Recording redaction is best effort. Keep the local development interface private.

## Reviewed replies and contextual acknowledgments

Approved whole-phrase holds such as `Please wait a moment while I check.` return **Of course, take
your time.** without router, model or tool calls. Only approved phrases match, allowing case/whitespace
variations while retaining additional clauses and punctuation. A hold plus a new offer still reaches Qwen.

BGE can select authored neutral acknowledgment wording while the executor works. These utterances are
recorded separately from the final response and do not imply improved substantive inference latency.

Semantic answer matches remain **shadow-only**. Similarity cannot prove that prices, constraints or
questions are unchanged. Optional JudgeCat infrastructure exists in YourMeow, but automatic verification,
promotion and session mining are disabled in NegoCat. New cached replies do not automatically learn
from conversations, and authored seeds are not human preference labels.

Research reference: Singh et al., [*Asynchronous Verified Semantic Caching for Tiered LLM
Architectures* (2026)](https://arxiv.org/abs/2602.13165), which informs CacheCat's design. The current
exact-reply/shadow-only integration is not a full reproduction of its dynamic promotion approach.

## Evaluation and known limitations

- Schema-valid arguments can still be unsupported by conversation facts. No general semantic grounding
  enforcement is implemented.
- A correct tool result does not guarantee accurate final prose or a complete negotiation workflow.
- Qwen can omit known terms, invent explanations or fail to request approval for an eligible offer.
- The immediate approval reply removes synthesis after a successful recommendation; it does not force
  the model to request that recommendation in the first place.
- Local inference can take tens of seconds. Acknowledgments help responsiveness but do not solve this
  latency. Memory pressure, model residency and server versions affect behavior.
- Streamed drafts are provisional. Invalid/incomplete structured output never authorizes tool execution.
- Stopping a request cannot guarantee synchronous work or remote inference instantly stops.

Latest approval-handoff verification snapshot: **86 NegoCat tests passed**; framework **412 passed,
1 skipped**, frontend **70 passed**. These are prior recorded results, not fresh tests for this README edit.

Two recent hold simulations passed the cache-boundary checks; only **one of two** completed the full
approval workflow. Earlier three-simulation evidence also includes an unresolved correction/offer-recording
failure. Preserve failures rather than repeatedly regenerating them until successful.

```bash
python -m pytest -q
python -m ruff check negocat tests
# New isolated output directories; live checks make real local inference requests:
python examples/verify_cachecat.py --output /tmp/negocat-cache-new-check
python examples/verify_contextual_negotiation.py --output /tmp/negocat-new-simulations
```

The original 18-case reliability dataset and later replay/negotiation fixtures are development regression
sets, not evidence of general reliability. See the reports below for exact inputs, configurations and outputs.

## Future goals: voice, evaluation and training

1. **Browser voice simulation:** LiveKit voice adapter, speech recognition and ElevenLabs streaming
   TTS around the existing runtime. Preserve interruption/cancellation semantics and record what was
   actually heard, not merely generated. Proposed, not implemented.
2. **Supervised phone negotiation:** SIP/carrier integration, test-number calls, IVR/DTMF, holds,
   transfers and customer takeover. Real-call permissions, recording rules and provider verification
   need explicit design before deployment.
3. **Real acceptance controls:** separate from simulation approval; specific-term authorization,
   changed-offer invalidation and auditable execution boundaries.
4. **CacheCat / JudgeCat:** evaluate background verification and future safe alias promotion before
   enabling automatic reuse beyond reviewed exact replies.
5. **MeowEval and richer evaluation:** test full task success, grounding, corrections, approval,
   spoken-number accuracy and quality-versus-latency using held-out cases.
6. **SFT / DPO experiments:** curate representative demonstrations and preference pairs, preserve label
   provenance, train separately and compare against the base model on unseen cases. No fine-tuning,
   DPO, PPO or trained routing classifier is currently running.

Preference Lab already supports blind comparisons and strict exports through YourMeow. It generates
model-only candidates without executing tools. Current DPO-oriented exports exclude tool-related
contexts; collecting pairs is not training, and different trajectories are not automatically comparable
identical-context pairs. Human review and dataset separation remain necessary.

[Final voice/telephony proposal](../YourMeow/docs/negocat-voice-and-telephony-proposal.md): LiveKit +
ElevenLabs TTS, replaceable STT, browser first and supervised telephone pilots later. Service accounts,
paid inference/audio, deployment and real calls are future decisions, not enabled by this README.

## Architecture and evidence

NegoCat owns negotiation prompts, brief/state, permissions and tools. YourMeow owns orchestration,
validation, recording, Studio and reusable routing/cache interfaces. **Dependency direction: NegoCat →
YourMeow.** No negotiation logic belongs in the framework core.

- [Negotiator setup, lifecycle and privacy](../YourMeow/docs/negotiator-mode.md)
- [Negotiator reliability improvements](../YourMeow/docs/negotiator-reliability-improvements-report.md)
- [Trusted source references](../YourMeow/docs/negotiator-source-reference-report.md)
- [Arch-Router](../YourMeow/docs/arch-router.md) and [PlanCat](../YourMeow/docs/plancat.md)
- [Structured calling](../YourMeow/docs/constrained-tool-calling.md), [streaming](../YourMeow/docs/streaming-verification.md)
- [Sessions](../YourMeow/docs/sessions.md) and [Preference Lab / DPO export](../YourMeow/docs/preferences.md)
- [Inference benchmarks](../YourMeow/docs/inference-benchmark-report.md), [negotiation timeout measurements](../YourMeow/docs/negotiator-timeout-benchmark-report.md)
- [CacheCat](../YourMeow/docs/cachecat.md), [contextual acknowledgment simulations](../YourMeow/docs/contextual-acknowledgements-report.md), [reviewed-hold simulations](../YourMeow/docs/reviewed-hold-fast-path.md)
- [Engineering lessons and interview explanations](../YourMeow/docs/engineering-lessons.md)

Historical reports and archived experiments retain earlier defaults and failures. They remain evidence
of those versions; this README describes the current development path. Cross-repository relative links
assume sibling checkouts; consult the YourMeow repository's `docs/` directory when reading on GitHub.

## References and acknowledgments

NegoCat reuses these projects through YourMeow or its explicitly configured local services:

- [LiteLLM](https://docs.litellm.ai/) for model access and
  [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) for the execution loop.
- [MLX Serve](https://github.com/ddalcu/mlx-serve), [MLX](https://github.com/ml-explore/mlx) and
  [LM Studio](https://lmstudio.ai/docs/developer) for the inspected local inference paths.
- [Qwen 3.5 9B MLX 4-bit](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit) for execution;
  [Arch-Router-1.5B GGUF](https://huggingface.co/katanemo/Arch-Router-1.5B.gguf) for reasoning selection;
  [BGE small v1.5 MLX 4-bit](https://huggingface.co/mlx-community/bge-small-en-v1.5-4bit) for optional embeddings.
- [Qdrant](https://qdrant.tech/documentation/) for optional semantic shadow retrieval and
  [SQLite](https://www.sqlite.org/docs.html) for local persistent records.
- [*Arch-Router: Aligning LLM Routing with Human Preferences*](https://arxiv.org/abs/2506.16655)
  and Singh et al.'s [verified semantic caching paper](https://arxiv.org/abs/2602.13165) for the related
  research. The current cache is not a full reproduction of the latter.

Negotiation reference: Chris Voss with Tahl Raz, [*Never Split the Difference: Negotiating As If
Your Life Depended On It* (2016)](https://www.blackswanltd.com/never-split-the-difference).
The [Negotiator prompt](negocat/prompts.py) draws on tactical empathy, tentative labeling, mirroring
and calibrated questions. These are behavioral guidelines, not a trained implementation of the book
or a guarantee of negotiation outcomes; customer constraints and authorization take precedence.

Future work references: Rafailov et al.'s [DPO paper](https://arxiv.org/abs/2305.18290),
[LiveKit](https://docs.livekit.io/agents/), [ElevenLabs](https://elevenlabs.io/docs),
[Deepgram Flux](https://developers.deepgram.com/docs/flux/quickstart) and
[Twilio SIP trunking](https://www.twilio.com/docs/sip-trunking). Training, voice and telephony remain
proposed; listing a reference does not mean that integration is implemented.

See [YourMeow's references](../YourMeow/README.md#references-and-acknowledgments) for the shared
framework stack. Attribution does not imply endorsement; upstream software and models retain their
respective licenses.
