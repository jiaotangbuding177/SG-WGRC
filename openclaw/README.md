# Run SG-WGRC with OpenClaw

The executor runs a fresh Linux/amd64 container for each episode. This directory includes the host/container adapter, the request meter and the image recipe. An engine image supplies the OpenClaw CLI, its gateway, and the tools that the agent calls. Choose one of the two image sources below. Run all commands from the SG-WGRC repository root.

## Build the compatible image from public sources

The recorded engine version is **OpenClaw 2026.9.5**, Git commit **ec9c1a13db8938e5a3eaa51fca2e981cde2395a9**. The first command uses that commit's own Dockerfile, pnpm lockfile and reviewed Node base-image digests. It stamps the revision in the CLI build information. The second adds the public sample's document, calendar and browser tools. Use a native Linux/amd64 Docker Engine or an amd64 Docker Desktop Linux container engine. The default Docker build driver must share the local image store across both builds. Building the core needs network access to GitHub and the upstream package registries, and memory for the upstream Node build.

```sh
docker build --platform linux/amd64 --build-arg GIT_COMMIT=ec9c1a13db8938e5a3eaa51fca2e981cde2395a9 --build-arg OPENCLAW_DOCKER_BUILD_VERSION=2026.9.5 -t sgwgrc/openclaw-core:ec9c1a1 https://github.com/openclaw/openclaw.git#ec9c1a13db8938e5a3eaa51fca2e981cde2395a9
docker build --platform linux/amd64 -t sgwgrc/openclaw:2026.9.5-compatible -f openclaw/Dockerfile openclaw
```

The compatible image includes Python, Chromium, Chinese fonts, LibreOffice, Pandoc, Poppler, Tesseract, and Python packages for DOCX, XLSX, PPTX, PDF, HTML testing and ICS calendars. The Python tool versions come from the archived image's package inventory. System packages follow the available Debian Bookworm revisions. The historical laboratory image also contains a broader set of experimental tools, including speech and video tools. The compatible build has its own image identity and cost results should identify the image actually used.

[Upstream release](https://github.com/openclaw/openclaw/releases/tag/v2026.9.5) · [Upstream build recipe at the exact commit](https://github.com/openclaw/openclaw/blob/ec9c1a13db8938e5a3eaa51fca2e981cde2395a9/Dockerfile)

## Import the original laboratory image

If you hold the archived `openclaw-2026.9.5-amd64.tar`, use Python 3.11 or later. The first command verifies the entire archive and every OCI blob offline. The second repeats verification, loads the archive, identifies it by manifest or configuration digest, tags it locally and checks the CLI version in an offline container. The tar was distributed separately by the project.

```sh
python openclaw/image.py --verify-only /path/to/openclaw-2026.9.5-amd64.tar
python openclaw/image.py --load /path/to/openclaw-2026.9.5-amd64.tar
```

| Frozen identity | Value |
| --- | --- |
| Transfer file size | 3,338,281,472 bytes |
| Transfer SHA-256 | `8ef9dcd9619e2c907702d48362ddf1415b6ee6281ac73c94d50625bbf4ce5e44` |
| OCI manifest | `sha256:97a0f55bec1ef293c15ddd5a17cc843050387bd2369dcf2fd388b1afd40810a2` |
| OCI configuration | `sha256:9ec79be86b47dd8836a1b7e0096a2c6d473d93792f9a0147c431615b8a362393` |
| Image platform and layer count | `linux/amd64`, 45 layers |
| Local tag after import | `sgwgrc/openclaw:2026.9.5-frozen` |

[Original transfer manifest](https://github.com/jiaotangbuding177/WRD_dataset/blob/d8817cdfec80930d1cd4cc780288b1dce913d185/TRANSFER_MANIFEST.json) · [Historical image handoff](https://github.com/jiaotangbuding177/WRD_dataset/blob/d8817cdfec80930d1cd4cc780288b1dce913d185/OPENCLAW_RESTORE.md)

## Verify the image and start an episode

The examples below use the compatible tag. Substitute `sgwgrc/openclaw:2026.9.5-frozen` after importing the archive. The first two checks run offline without model credentials. The second actually creates and reopens a DOCX file in the disposable container and checks that Chromium starts.

```sh
docker run --rm --network none --entrypoint openclaw sgwgrc/openclaw:2026.9.5-compatible --version
docker run --rm --network none --entrypoint python sgwgrc/openclaw:2026.9.5-compatible -c "import subprocess; from docx import Document; d=Document(); d.add_paragraph('probe'); d.save('/tmp/probe.docx'); assert Document('/tmp/probe.docx').paragraphs[0].text=='probe'; subprocess.run(['chromium','--headless','--disable-gpu','--no-sandbox','--dump-dom','data:text/html,<title>probe</title>'],check=True)"
python sgwgrc.py doctor --image sgwgrc/openclaw:2026.9.5-compatible
```

Configure the builder model and the private actor endpoint as described in the [project README](../README.md). Launch the pipeline with the same image for every arm:

```sh
python sgwgrc.py build --image sgwgrc/openclaw:2026.9.5-compatible --work ../sgwgrc-runs
python sgwgrc.py validate --image sgwgrc/openclaw:2026.9.5-compatible --work ../sgwgrc-runs
```

The host adapter writes a request, starts the image and mounts fresh workspace and transport directories for the native agent. On a local Linux Docker Engine it shares these two directories with the invoking user's group and maps the relay to the bridge address used by the run. The image keeps its built-in `node` user. The Linux setup assumes a rootful local engine with its default bridge and without user-namespace remapping. The actor's upstream model configuration stays on the host. The container receives a per-episode relay token.
