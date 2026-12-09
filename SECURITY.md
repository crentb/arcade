# Security policy

## Supported versions

Security fixes are made on `main` and ship in the next release. The latest release is supported.

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub: open this repository's **Security** tab and select **Report a vulnerability**. Please do not open a public issue for a security report.

Each report is acknowledged and triaged. A confirmed vulnerability is fixed on `main`, released, and recorded in [CHANGELOG.md](CHANGELOG.md) once a fixed version is available.

## Threat model

- **Model files.** Trained networks are stored and loaded as weights only (`torch.load(..., weights_only=True)`), so loading a model file does not execute code from it. Load models you trained or obtained from a source you trust all the same: weights decide what a network outputs.
- **Data files.** Radar images are read from zip archives with the standard library and parsed with `scipy.io.loadmat`; nothing is ever extracted to disk, so member paths inside an archive cannot write outside it. Process archives from sources you trust.
- **Outputs.** Every writer refuses to replace an existing file or to write into a folder that already holds results, so a run cannot silently overwrite earlier work.
- **No network access.** The package makes no network requests; the data set is obtained separately from its publisher.

## Automated checks

Every change must pass the continuous-integration gate before it merges, and the same gate re-runs weekly on `main`:

- **Secrets:** gitleaks over the full git history (also available as a pre-commit hook).
- **Static analysis:** bandit on the package, and CodeQL (`security-extended`) on the Python code and the GitHub Actions workflows once the repository is public.
- **Dependencies:** pip-audit against known-vulnerability databases, dependency review on every pull request (public repository), and Dependabot version and security updates.
- **Container:** a trivy scan of the image that blocks fixable CRITICAL and HIGH findings, and an SPDX software bill of materials, signed keylessly with cosign once the repository is public.
- **Pipeline hardening:** every GitHub Action is pinned to a full commit SHA, workflow tokens are least-privilege, and the OpenSSF Scorecard assesses the repository weekly once it is public.
- **Releases:** distributions are published to PyPI through Trusted Publishing (no stored tokens, with digital attestations), and container images are signed by digest with cosign and carry SLSA build provenance.
