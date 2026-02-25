# Foundry Voice

A voice chat agent powered by [Azure AI Foundry VoiceLive](https://learn.microsoft.com/azure/ai-services/agents/), with both a terminal client and a web UI.

## Setup

1. **Create a virtual environment**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Set up a Foundry agent with your own knowledge**

   In [Azure AI Foundry](https://ai.azure.com/), create a new agent and attach your own data sources (files, Azure AI Search indexes, etc.) as knowledge. This lets the agent answer questions grounded in your content. See the [Foundry agents documentation](https://learn.microsoft.com/azure/ai-services/agents/) for details.

4. **Configure environment** — create a `.env` file with:

   ```
   AZURE_VOICELIVE_ENDPOINT=<your endpoint>
   AZURE_VOICELIVE_AGENT_NAME=<agent name>
   AZURE_VOICELIVE_PROJECT_NAME=<project name>
   AZURE_VOICELIVE_VOICE=en-US-Ava:DragonHDLatestNeural   # optional
   ```

## Usage

### Terminal (microphone + speaker)

```bash
python agent.py
```

### Web UI

```bash
python web_app.py
```

Then open [http://localhost:8765](http://localhost:8765) in your browser and start talking.

![Agent Web UI](images/agent-web.png)


