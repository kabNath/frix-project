# Deploying this Space

The payload is this directory plus `app.py` and the `frix/` package from the
repository root. `requirements.txt` pins the **published PyPI release**, so the
Space runs the same code `pip install frix==0.1.0` gives anyone else.

```bash
mkdir -p /tmp/frix-space && cd /tmp/frix-space
cp -r <repo>/frix <repo>/app.py <repo>/LICENSE .
cp <repo>/spaces/README.md <repo>/spaces/requirements.txt .

hf repo create Nathan226/frix --repo-type space --space_sdk gradio -y
hf upload Nathan226/frix . . --repo-type space \
  --commit-message "FRIX execution cost laboratory v0.1.0"
```

Verify after the build finishes:

```bash
curl -sI https://nathan226-frix.hf.space | head -1     # expect 200
```

Report it deployed only once that returns 200 and the page loads.

## Verified before packaging

The application was launched locally and probed: **HTTP 200, 92 components,
4 event handlers, four tabs** (`1. Execution lab`, `2. Cost anatomy`,
`3. Friction sweep`, `4. Selection protocol`), clean shutdown.
