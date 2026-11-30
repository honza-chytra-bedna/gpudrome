<!-- SPDX-License-Identifier: Apache-2.0 -->
# Examples

| Path | Copy it to |
|---|---|
| `catalog/` | `<data root>/registry/gpudrome-config/` (better: your own git repo, cloned there or wherever `GPUDROME_CONFIGS_DIR` points) |
| `dispatch.json` | `<data root>/registry/dispatch.json` — request lane, optional |
| `jobtypes.json` | `<data root>/registry/jobtypes.json` — job lane, optional |
| `systemd/` | `~/.config/systemd/user/` — adjust the checkout path first |
| `caddy/Caddyfile` | your TLS front |

`dispatch.json` maps **sha256(token)** to a priority class; the value in the
example is a placeholder that matches no token. Get yours with:

```bash
printf '%s' "$TOKEN" | sha256sum
```

`jobtypes.json` names a profile (`chat`) that must serve the proxy's upstream
port (8081 by default).
