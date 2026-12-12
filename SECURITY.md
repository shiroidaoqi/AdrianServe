# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Security Advisories (or by contacting the maintainers directly without opening a public issue).

When reporting, include:
- A clear description of the issue and potential impact
- Steps to reproduce or a minimal proof of concept
- Any suggested mitigations if known

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Security Architecture Highlights

- **Loopback-by-default binding**: AdrianServe listens on `127.0.0.1` by default. Binding to non-loopback addresses enforces password authentication and disables `local_bypass`.
- **Tuning Firewall**: All agent-proposed and UI-proposed engine parameter patches pass strict JSON Schema validation (`schema/tuning_patch.schema.json`) with `additionalProperties: false`, rejecting admin flags (`--host`, `--port`, `--api-key`, `--model`) and shell metacharacters.
- **Secret isolation**: Sensitive tokens (`hf_token`, `new_api_token`) and salted PBKDF2-HMAC-SHA256 password hashes are stored separately in `secrets.json` with restrictive file permissions and redacted from configuration APIs and exported community recipes.
- **Download integrity**: Engine archives and model weights verify SHA-256 / ETag checksums, reject zip-slip path traversal, and require explicit user approval for agent-requested model downloads unless auto-download quota is explicitly enabled.
