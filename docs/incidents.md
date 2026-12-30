# Incidents of the official campaign

Problems found after the protocol was frozen, on 2026-12-30.

## 1. Containers not created at the first launch

- **When:** 2026-12-30, 09:44 (UTC-3), at the first launch on commit `a9e45f9`.
- **What happened:** Podman could not create the GPU and CPU containers (`No space left on device`). No container process started, no test file was opened by a campaign and no result was written.
- **Cause:** the official container hides `data/raw` behind an empty 1 MiB temporary file system. By default, Podman copies the hidden directory into it, and the 45 MiB of source files do not fit. The rehearsal did not show the problem because `data/raw` was empty there.
- **Correction:** option `notmpcopyup` in `tools/campaign.py`. It also ensures that the source files are really absent from the container.
- **Effect on the protocol:** none. The code in `src/`, the configuration, the lock and the manifest are unchanged. The full suite was run again on the new commit before the second launch.
