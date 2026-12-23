# Security & Privacy

Podmetrix is built so your footage never leaves your control.

## Where your video goes

**Nowhere.** Analysis runs on the backend *you* choose:

- **Local GPU** — the video, frames, and transcript are processed entirely on
  your own machine. Nothing is uploaded, ever.
- **Cloud API** — frames and transcript are sent only to the provider you pick
  (OpenAI or Google Gemini), using *your own* API key, under your own account
  and their terms. Podmetrix is never in the middle.

There is no Podmetrix server, no account, no upload, no cloud storage.

## The hosts Podmetrix contacts

1. **Your chosen backend** — the local URL you enter, or your cloud provider.
2. **Hugging Face** — once, to download the Whisper `small` speech model the first
   time a transcript run needs it (a container keeps it in its cache volume).

That is the whole list. No analytics, no telemetry, no phone-home, no license
check. `tests/test_no_egress.py` scans the project's `.py` files for hardcoded
`http(s)://` hosts and fails the build if one is not on its allowlist. It does not
watch what libraries do at run time, so it guards against hardcoded hosts; it does
not prove the list above.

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
