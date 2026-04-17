# Security Policy

## Supported Versions

Only the current `main` branch is considered supported for security fixes.

## Reporting a Vulnerability

If you find a security issue, do not open a public issue with secret material.

Please report:

- hard-coded credentials
- exposed session files
- leaked logs
- public sample data that should not be published
- unsafe defaults that reveal private infrastructure

## What to Include

When reporting, include:

- file path
- line number if available
- brief description of the exposure
- why it matters

## Safe Publishing Checklist

Before publishing the repo:

- remove `config.json`
- remove `sessions/`
- remove `logs/`
- remove generated model artifacts
- remove sample datasets that reveal private sources
- remove local workspace files if they are not needed publicly

## Contact

Use your preferred private channel for disclosure before public release.

