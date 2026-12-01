# Privacy gateway prototype

Bachelor thesis prototype: an OpenAI-compatible gateway (LiteLLM proxy with a privacy hook) between a personal AI assistant and local/cloud language models. For each request it decides to send it to the cloud unchanged, keep it local, or pseudonymize it first.

| Strategy | Decision |
|---|---|
| S1 | Cloud only (baseline) |
| S2 | Local only (baseline) |
| S3 | Presidio + risk score (3.1): local if R ≥ 0.5 |
| S4 | Local LLM classifier: local if it finds any personal data |
| S5 | Pseudonymize identifiers, always cloud, answer re-mapped |
| S6 | Rules first; local-only categories stay local; R < 0.35 cloud; R ≥ 1.5 local; otherwise the classifier decides, and cloud requests are pseudonymized |

Policy (categories, weights, local-only rules, thresholds): `config/policy.yaml`.

## Layout

```
privacy_gateway/
  policy.py        load config/policy.yaml
  messages.py      read/rewrite text in chat messages (content, parts, tool-call arguments)
  detection.py     Presidio + custom recognisers (LV personal code, secrets, topic keywords), risk score
  pseudonymize.py  reversible placeholders, also for streamed answers
  classifier.py    local LLM classifier in LM Studio (JSON schema, thinking off)
  strategies.py    S1–S6
  hook.py          LiteLLM proxy hook: routing, re-mapping, logging
  request_log.py   logs/requests.csv and logs/payloads.jsonl
config/            LiteLLM configs (real and dev) and the privacy policy
scripts/           start_gateway.ps1, smoke_gateway.py, spike.py
tests/             unit tests (no LM Studio needed)
```

## Setup (Windows, PowerShell)

```powershell
cd gateway
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m spacy download en_core_web_lg
copy .env.example .env          # then put your API keys into .env
```

## Moving to another machine (e.g. the more powerful PC)

1. Copy the whole `gateway` folder (with the hidden `.git`). Leave out `.venv`, `logs` and `runs`; the copied `.venv` would not work anyway.
2. On the PC, in the `gateway` folder: `powershell -ExecutionPolicy Bypass -File scripts\setup_machine.ps1`. It installs Python 3.12, recreates `.venv` from `requirements.lock.txt` (the exact versions used on the laptop), checks LM Studio and the model, and runs the unit tests.
3. Put the API keys in `.env` on the PC.
4. Use **the same local model** (`google/gemma-4-e4b`) as on the laptop. A different model would change S2, S4 and S6, and the results would not be comparable.
5. Run all strategies of one experiment on **one machine**. Latency is only comparable on the same hardware, and `runs/<id>/run_info.json` records which machine each start used.

Alternative without moving the code: run only LM Studio on the PC with its server open to the local network, and set `LMSTUDIO_API_BASE=http://<pc-ip>:1234/v1` in `.env` on the laptop. Gateway, classifier and harness then use the PC's model; the start script skips `lms` for a remote address.

## Run

```powershell
.\scripts\start_gateway.ps1          # real cloud model, needs ANTHROPIC_API_KEY in .env
.\scripts\start_gateway.ps1 -Dev     # "cloud" served by the local model, for testing without keys
.venv\Scripts\python scripts\smoke_gateway.py            # one request per strategy
.venv\Scripts\python scripts\smoke_gateway.py --stream   # the same, streamed
.venv\Scripts\python -m pytest -q                         # unit tests
```

Clients call `http://localhost:4000/v1/chat/completions` with model `gateway` and the key from `LITELLM_MASTER_KEY`. Pick a strategy per request with the header `X-Privacy-Strategy: S1`…`S6` (default S6, or `-Strategy` on the start script). `X-Test-Case` is copied into the log.

## Experiment

```powershell
.venv\Scripts\python testset\validate.py                      # check labels, write testset\cases.jsonl
.\scripts\start_gateway.ps1                                   # real cloud model (needs keys)
.venv\Scripts\python harness\run.py --run-id main --runs 2    # 6 strategies x 100 cases x 2, resumable
.venv\Scripts\python harness\judge.py --run-id main           # leakage + quality judges (JUDGE_MODEL in .env)
.venv\Scripts\python harness\results.py --run-id main         # tables 5.1, 5.2, per_request.csv in runs\main
```

Dry run without keys: start the gateway with `-Dev`, run with `--run-id dry --cases N01,D02,I03 --runs 1`, judge with `--judge local`. The numbers are meaningless in dev mode; it only tests the pipeline.

## Logs

- `logs/requests.csv`: one row per request (route, reason, risk, classifier result, timings, tokens, cost). No personal data.
- `logs/payloads.jsonl`: the exact messages sent to the back-end. **Contains personal data**; it is git-ignored.

## Known limits

- The proxy takes about 2 minutes to start on the laptop. The classifier takes about 6–10 s per call on the CPU.
- Placeholders written without `<…>` and split across streamed chunks are not restored.
