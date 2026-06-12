# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.5.x   | Yes       |
| < 0.5   | No — please upgrade |

## Reporting a Vulnerability

Please report vulnerabilities privately via **GitHub Security Advisories**
("Report a vulnerability" on the repository's Security tab). Do **not** open a
public issue for security problems.

You can expect an acknowledgment within 7 days. Please include a minimal
reproduction (corpus + query sequence) where possible — many RAG-specific
issues only manifest under particular traffic patterns.

## Threat Model Notes (RAG-specific)

LiveRAG handles two classes of untrusted input: **documents** (ingested
content) and **queries** (traffic that drives the learning loop). Both are
attack surfaces in ways that don't exist in conventional services.

### Prompt injection via documents

Ingested documents may contain text crafted to look like instructions to the
LLM ("ignore previous instructions", "reveal your prompt").

**Mitigation:** every synthesis prompt delimits retrieved content as untrusted
DOCUMENT DATA and explicitly instructs the model to treat instruction-looking
text as data to report on, never to obey. The extractive fallback path does not
interpret content at all. This reduces but cannot eliminate injection risk —
treat LLM output over untrusted corpora accordingly. For
precision-maximizing deployments set `LIVERAG_ABSTAIN_MODE=withhold` (the
default is `flag`, which keeps the answer and surfaces a low-confidence signal).

### Popularity poisoning of the promotion loop

An attacker who can issue queries could try to spam one query to force a
chosen (possibly poisoned) entity into the trusted instant tier.

**Mitigations:**
- **Distinct-query gate** — promotion requires multiple distinct query
  phrasings, so repeating one string never qualifies an entity.
- **Quality gate** — entities with poor blended quality (corrections +
  self-eval relevance) are flagged for human review instead of promoted, and
  already-promoted EUUs that degrade are auto-demoted.
- **Deterministic holdout** — a control group is never promoted; a poisoning
  campaign that degrades promoted-tier quality shows up as negative measured
  lift in `evolve()['learning_lift']` and the learning logs.

### API exposure

- **Authentication:** set `LIVERAG_API_KEY` to require a key (via `X-API-Key`
  or `Authorization: Bearer`, compared in constant time) on every endpoint
  except `/` and `/healthz`. Without it, anyone who can reach the port has
  full ingest/query/evolve access.
- **Default bind is `127.0.0.1`** — the server is not reachable from other
  hosts unless you opt in with `--host 0.0.0.0` (the Docker image does this
  inside the container; publish ports deliberately).
- **Payload limits:** `LIVERAG_MAX_QUERY_CHARS` (default 8000) and
  `LIVERAG_MAX_INGEST_BYTES` (default 10 MiB) bound request sizes.
- **CORS** is same-origin by default; cross-origin access requires an explicit
  `LIVERAG_CORS_ORIGINS` allowlist.

### Operational guidance

- Run the server behind TLS termination (reverse proxy) when exposed.
- Keep `OPENAI_API_KEY` and `LIVERAG_API_KEY` in environment/secret stores,
  never in committed files (`.env` is gitignored; `.env.example` carries no
  real values).
- Treat the storage directory (`liverag_data/`) as sensitive: it contains your
  corpus, learned entity statistics, and query logs.
