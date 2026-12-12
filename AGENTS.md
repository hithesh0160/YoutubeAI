# Memorix project support

- At the start of a new task in this repository, use Memorix project context when its MCP tools are available.
- For a long-running or HTTP control-plane session, start a session with this repository's absolute `projectRoot`; do not join coordination unless the task uses it.
- Save only durable, verified project architecture, decisions, and gotchas as project-scoped memories. Keep source files and documentation authoritative.
- Never store credentials, tokens, `.env` contents, uploaded videos, raw transcripts, or other sensitive user data in Memorix.
- If Memorix is unavailable, continue the task without blocking and use the CLI diagnostics if installed.
