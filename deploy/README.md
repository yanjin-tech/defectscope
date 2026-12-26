# VPS + custom-domain deployment

Requirements:

- A public VPS with Docker and Docker Compose.
- A domain (for example `defectscope.example.com`) with an A/AAAA record
  pointing at the VPS public IP.
- Inbound TCP 80 and 443 allowed on the VPS firewall. Caddy handles Let's
  Encrypt certificates automatically.

On the VPS, from the project directory:

```bash
cp .env.example .env
# edit .env so DEFECTSCOPE_DOMAIN is the real domain
docker compose up -d --build
docker compose ps
```

Open `https://<DEFECTSCOPE_DOMAIN>`.

The `defectscope_runs` Docker volume persists `/data/runs` across restarts.
If the VPS has no Docker yet, install Docker Engine and the Compose plugin
from Docker's official repository before running the commands above.

This is a public service once DNS and ports are live. Before exposing a
production instance, add an access gate (HTTP basic auth, SSO, or a private
network) because image reconstruction and SIREN runs consume CPU time.
