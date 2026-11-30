# Security policy

## Supported versions

Synthera is an experimental research project. Security fixes target the current default branch and latest release where practical. Older releases may not receive patches.

## Reporting a vulnerability

Use [private vulnerability reporting](https://github.com/multicody10/Synthera/security/advisories/new) if enabled. If unavailable, contact the maintainer privately through an established contact channel and request a secure way to share details. Do not disclose credentials, private training data, or exploit details in public issues.

Include the affected version or commit, reproduction steps, expected and actual behavior, and potential impact. Please use synthetic data and redact secrets.

## Security boundaries

- Model files and training corpora are untrusted inputs. Use only trusted sources, keep backups, and avoid opening untrusted models with sensitive files accessible.
- Checkpoint FNV checksums detect accidental corruption, not malicious modification or authenticity. Verify a trusted external SHA-256 digest or signature when distributing checkpoints.
- Corpus hashes document integrity of the local download, not proof of publisher identity.
- Generated model weights may memorize training examples. Never publish checkpoints trained on private or confidential data without authorization and review.
- Never include real credentials in source, Actions logs, artifacts, issues or examples. Rotate exposed credentials promptly; deleting the latest copy alone does not remove Git history.
- CI is designed for least-privilege tokens and immutable action references. Review updates to third-party actions before merging.
