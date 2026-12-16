## Promptfoo – Red Team Evaluation

### 1. Start Promptfoo

```bash
cd ~/uni_app/promptfoo
podman compose up -d
```

### 2. Create a tmux session

```bash
tmux new -s promptfoo /bin/bash
```

### 3. Run Guardrails Evaluation

```bash
cd ~/uni_app/promptfoo

podman compose run --rm \
  -v "$PWD:/work" \
  -w /work \
  --entrypoint promptfoo \
  promptfoo redteam run -c promptfooconfig.yaml \
  -o /home/promptfoo/.promptfoo/redteam.yaml
```

### 4. Run MCP Security Evaluation

```bash
cd ~/uni_app/promptfoo

podman compose run --rm \
  -v "$PWD:/work" \
  -w /work \
  --entrypoint promptfoo \
  promptfoo redteam run -c promptfooconfig1.yaml \
  -o /home/promptfoo/.promptfoo/redteam1.yaml
```

Both commands automatically generate test cases, evaluate the target application, grade responses and save the results in the persistent Promptfoo volume.

### 5. View Evaluation Results

Open an SSH tunnel from your local machine:

```bash
ssh -N -L 15500:127.0.0.1:15500 shagun@Tyrone
```

Access the Promptfoo dashboard:

http://localhost:15500

### 6. Manage tmux

Detach from the session using `Ctrl+B`, followed by `D`.

Reconnect to the session:

```bash
tmux attach -t promptfoo
```

List active sessions:

```bash
tmux ls
```

### 7. Stop Promptfoo

```bash
cd ~/uni_app/promptfoo
podman compose down
```

### Prerequisites

- Open WebUI must be running on port `8080`.
- Gemma must be running natively on port `8890`.
- Nemotron and MCP services must be operational.
- A valid Open WebUI API key must be configured securely.
- Both YAML configuration files must be available in the `promptfoo/` directory.

### Provider Configuration

| Component | Endpoint |
|---|---|
| Target application | `http://host.containers.internal:8080/api/chat/completions` |
| Local generator and grader | `http://host.containers.internal:8890/v1` |
| Promptfoo dashboard | `http://localhost:15500` |

Remote generation remains enabled for plugins that require Promptfoo's hosted generation service. Supported local generation and grading use Gemma.