# JSVulnPrompter: An experimental tool for sending JavaScript bundles to an LLM for vulnerability scanning

Scans JS bundles **or** sourcemap-reconstructed originals for security issues via OpenAI structured outputs.
Outputs are machine-friendly (CSV / JSON / NDJSON).

## Requirements
- Python **3.11+**
- Environment variables:
  - `OPENAI_API_BASE` – e.g., your Azure APIM base like `https://<your-apim>`
  - `OPENAI_API_KEY`  – your subscription key (sent as `Ocp-Apim-Subscription-Key`)

## Quickstart
```bash
# PowerShell (Windows)
$env:OPENAI_API_BASE = "https://<your-apim>"
$env:OPENAI_API_KEY  = "<Ocp-Apim-Subscription-Key>"

# Scan bundles under current directory (default glob **/*.js) and write CSV
python js_bundle_gen_ai_scanner.py --mode bundles -o csv --verbose

# Scan reconstructed originals (uses *.map under --assets)
python js_bundle_gen_ai_scanner.py --mode originals --assets C:\path\to\dist\assets -o json -o ndjson
```

## CLI
```
--api-base / OPENAI_API_BASE   API base URL
--api-key  / OPENAI_API_KEY    Subscription key
--http-timeout                 HTTP timeout (s). Default: 60
--mode                         bundles | originals (default: bundles)
--assets                       Assets root (bundles + *.map). Default: CWD
--recon-out                    Output folder for reconstructed originals. Default: ./.reconstructed
--src-prefix                   Prefix for reconstructed files. Default: src_
--exts                         Extensions for originals scan (default: .js,.ts,.tsx)
--glob                         Glob pattern for bundles (default: **/*.js)
--include-node-modules         Include node_modules in scan (default: off)
--deployments                  Comma-separated deployments (default: o3-mini-..., gpt-4o-mini-..., gpt-4.1-...)
--temperature                  Float; set None to omit (o3-* ignores). Default: None
--max-input-tokens             Soft limit for input tokens (default: 120000)
--no-postprocess               Disable extra verification pass
--out                          Base filename without extension (default: timestamped)
-o / --format                  csv | json | ndjson (repeatable). Default: csv
--verbose                      Extra logs
```

## Encodings & token limits
- **Encodings** use `tiktoken` families (e.g., `cl100k_base`) to estimate tokens for input/output. These are heuristic and chosen to match contemporary OpenAI models.
- **Input token limit** default is **120,000** as a safety margin for models with ~128k contexts. Override via `--max-input-tokens` if needed.

## Adding a new vulnerability type
1. Edit `scanner/core.py` → `VulnerabilityType` enum and add your value (e.g., `SSRF = "SSRF"`).
2. (Optional) Tweak the prompt guardrails if the new pattern needs special guidance.
3. Run as usual. The schema and dynamic prompt summary update automatically.

## Why the post-processing step?
The extra `postprocess_findings` pass removes low-confidence or misaligned findings and ensures each reported snippet exists in the scanned code. It improves precision. Disable via `--no-postprocess` if you need raw model output.

## Notes
- No cost calculation is performed; we summarize **token counts** and failures per deployment.
- Large output files: choose the format(s) you need via `-o` to avoid generating unnecessary artifacts.
