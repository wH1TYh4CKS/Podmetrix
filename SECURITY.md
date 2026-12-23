# Security & Privacy

Podmetrix is built so your footage never leaves your control.

## Where your video goes

**Nowhere.** Analysis runs on the backend *you* choose:

- **Local GPU** — the video, frames, and transcript are processed entirely on
  your own machine. Nothing is uploaded, ever.
- **Cloud API** — planned, not available: the server refuses cloud backends in this
  version. If it is added, frames and transcript would go only to the provider you
  pick, with your own API key.

There is no Podmetrix server, no account, no upload, no cloud storage.

## The hosts Podmetrix contacts

1. **Your chosen backend** — the model URL you enter.
2. **Hugging Face** — once, to download the Whisper `small` speech model the first
   time a transcript run needs it (a container keeps it in its cache volume).

That is the whole list. No analytics, no telemetry, no phone-home, no license
check. `tests/test_no_egress.py` scans the project's `.py` files for hardcoded
`http(s)://` hosts and fails the build if one is not on its allowlist. It does not
watch what libraries do at run time, so it guards against hardcoded hosts; it does
not prove the list above.

## Who can reach the server

The web server has no login, so it is kept to your own machine:

- `docker-compose.yml` publishes port 8765 on `127.0.0.1` only.
- The server answers only to the Host names `localhost`, `127.0.0.1` and `[::1]`
  (add more with `PODMETRIX_ALLOWED_HOSTS`, comma-separated).
- A video is accepted only if `ffprobe` finds a video stream in it. When
  `PODMETRIX_MEDIA_DIR` is set (the container sets it to `/media`) the file must also
  sit inside that folder. From source it is unset, so any readable video file is
  allowed; set it to restrict the server to one folder.

Do not start `podmetrix-serve --host 0.0.0.0` on a network you do not trust.

## Your API key

Your cloud API key is *your* secret.

- **Desktop:** stored in your operating system's keychain (Windows Credential
  Manager, macOS Keychain, or libsecret).
- **Container:** read from the `PODMETRIX_CLOUD_API_KEY` environment variable,
  because a container has no keychain.

Never in a plaintext file, never in the browser, never sent anywhere except the
provider you chose. The `GET /config` endpoint reports only *whether* a key is
stored — it never returns the key itself.

## Reporting

Open an issue, or contact the repository owner through GitHub.
