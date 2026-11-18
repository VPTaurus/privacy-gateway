# Privacy gateway prototype

Bachelor thesis prototype: an OpenAI-compatible gateway (LiteLLM proxy) between a personal AI assistant and local/cloud language models. Per request it decides to send the request to the cloud unchanged, keep it local, or pseudonymize it first (strategies S1–S6).

## Setup (Windows, PowerShell)

```powershell
cd gateway
py -3.12 -m venv .venv          # or the full path to python.exe
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m spacy download en_core_web_lg
copy .env.example .env          # then put your API keys into .env
```

LM Studio: `lms server start` and `lms load google/gemma-4-e4b`.

## Run the proxy

```powershell
.venv\Scripts\litellm --config config\litellm_config.yaml --port 4000
```

Clients call `http://localhost:4000/v1/chat/completions` with the key from `LITELLM_MASTER_KEY`.
