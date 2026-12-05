# Security

## How the app is exposed

- The server binds to `127.0.0.1` only. It is not meant to be reachable from
  other machines. Do not put it behind a public reverse proxy.
- Cloud API keys you enter (Google, OpenRouter, NVIDIA NIM) are stored in plain
  text in `clipboard.json` and `profiles.json` next to the app, on your own disk.
  These files are in `.gitignore`. Never commit them.
- Models and voices download on first use from their upstream hosts.

## Reporting a problem

Please open a private report through GitHub:
**Security → Report a vulnerability** on this repository.
Do not open a public issue for a security problem.
