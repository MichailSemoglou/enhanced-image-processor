# Security policy

## Supported versions

Security fixes target the latest 1.0.x release.

| Version | Supported |
| ------- | --------- |
| 1.0.x   | Yes       |
| < 1.0   | No        |

## Reporting a vulnerability

Do not open a public GitHub issue for a security issue. Report it privately through GitHub's [Security tab](https://github.com/MichailSemoglou/enhanced-image-processor/security) by selecting **Report a vulnerability**, or use the [advisory form](https://github.com/MichailSemoglou/enhanced-image-processor/security/advisories/new) directly.

If the private form is unavailable or you prefer email, send the report to [m.semoglou@tongji.edu.cn](mailto:m.semoglou@tongji.edu.cn) with `Security report` in the subject line.

### What to include

- The affected version from `image-processor --version` or the installed package metadata.
- Your Python version, operating system, and OpenCV and NumPy versions.
- A minimal reproducer. Use a synthetic image when possible and avoid attaching sensitive files.
- The observed impact and the conditions required to trigger it.
- An optional suggested fix or mitigation.
- How you would like to be credited, or whether you prefer to remain anonymous.

## What to expect

This project has one maintainer, so security reports are handled on a best-effort basis and response times are not guaranteed. I will acknowledge your report, assess its impact, and keep you updated while I prepare a fix. Please allow time for a patch release before public disclosure; I am happy to coordinate a disclosure date with you. Valid reports receive a GitHub security advisory and credit unless you prefer to remain anonymous. This project does not offer a bug bounty.

## Scope

This policy covers the repository code and the published `enhanced-image-processor` package: the library, the `image-processor` command, the benchmark script, and the benchmark notebook.

The package makes no network requests and collects no telemetry. It reads input images and writes output images at the paths supplied by the caller.

### In scope

- Vulnerabilities in this repository's code: the CLI, batch processing, and path handling.
- Problems caused by how this package calls OpenCV, NumPy, or tqdm, such as resource handling that makes an upstream flaw easier to trigger.

### Out of scope

- Vulnerabilities in OpenCV, NumPy, tqdm, and other third-party dependencies. Report those to the upstream project, and include details here if this package's usage makes the issue easier to trigger.
- Image quality issues, enhancement artifacts, and the limitations listed in the [README](README.md). Use the public issue tracker for those.

The package applies default limits of 256 MiB per input file and 100 megapixels per decoded image. Set `max_file_size` or `max_pixels` to `None` to disable a limit. The file-size check runs before decoding, and the pixel check runs after OpenCV decodes the image.

The package treats paths as trusted caller input, follows symbolic links, and includes paths and exception text in logs and batch status messages. It delegates image decoding to OpenCV and runs in your process with your permissions. Applications that process untrusted uploads should keep paths inside a dedicated directory, reject symbolic links as needed, isolate decoding in a separate process or container, and avoid exposing logs or status messages to untrusted users.

## Good-faith research

Good-faith security research is welcome. Respect privacy, and avoid data loss or service disruption while testing. I will not pursue legal action against researchers who follow this policy and disclose issues privately first.
