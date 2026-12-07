# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through the repository's **Security** tab, using **Report a vulnerability**.
Do not open a public issue for them. Include the Spark version, how the server was started, and steps to reproduce.

## What to expect from Spark's security model

- `spark serve` refuses to start without `--api-key` or `--no-auth`. By default it listens on loopback only.
- `--no-auth` is for the local machine. It also trusts private-network peers, so binding it to a non-loopback address
  prints a warning. Use `--api-key` behind a TLS-terminating reverse proxy for anything shared.
- The saved request log (`request-logs/`) contains prompts and replies. It is stored with owner-only permissions
  and is readable through `GET /api/logs` by whoever may use the interface.
- MCP servers start from the owner's `mcp.json` with the owner's rights. Spark's API cannot add commands to it.
- The GPU and CPU backends use `unsafe` code for FFI, memory-mapped weights and SIMD. Reports of memory-safety bugs
  triggered by a crafted GGUF file or API request are in scope.

## Supported versions

Security fixes go into the latest release.
