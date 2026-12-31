# Deploying Bullseye

`compose.yaml` runs on any Linux VM with Docker. The live demo uses the same setup.

**You need**
- A VM with at least 2 vCPU and 8 GB RAM (4 vCPU / 16 GB is better: one analysis keeps every core busy for minutes) and about 64 GB of disk. The backend image is about 4.3 GB.
- A DNS name that points to the VM. Caddy gets a Let's Encrypt certificate for it automatically.
- Inbound ports 80 and 443. Keep SSH restricted. Port 8000 (backend) must never be reachable from outside; Docker does not publish it.
- Docker with Compose v2.24 or newer, and Git LFS.
- **Your own ball model** at `backend/app/models/ball_detector/ball.pt` (see `README.md`). The image build stops without it.

## Build and start
```bash
git clone <this repository> bullseye && cd bullseye
git lfs install && git lfs pull
ls -l backend/app/models/ball_detector/ball.pt backend/app/models/hoop_detector/rim_yolo26s.pt   # real files, not small pointers
cp .env.example .env
sed -i 's/^SITE_ADDRESS=.*/SITE_ADDRESS=<DOMAIN>/' .env && chmod 600 .env
docker compose up -d --build
docker compose ps
docker compose logs web | grep -i -E "certificate obtained|error"
```
The site needs no API keys: voice is off on Linux and the pipeline does not call Gemini.

## Smoke test
```bash
D=<DOMAIN>
curl -s -o /dev/null -w "%{http_code} %{redirect_url}\n" http://$D/              # 308 to https
curl -s -o /dev/null -w "%{http_code} %{ssl_verify_result}\n" https://$D/         # 200 0
curl -s -o /dev/null -w "%{http_code}\n" https://$D/auth/me                       # 401
curl -s https://$D/docs | grep -ci swagger                                        # 0
head -c 100000 /dev/zero | tr '\0' a > /tmp/big.txt
curl -s -o /dev/null -w "%{http_code}\n" -X POST https://$D/auth/login -H "Content-Type: application/json" --data-binary @/tmp/big.txt   # 413
# Spoofed X-Forwarded-For must not dodge the login limit: expect 401 401 401 401 429 429.
# If every code is 401, take the site down.
for i in 1 2 3 4 5 6; do curl -s -o /dev/null -w "%{http_code} " -X POST https://$D/auth/login \
  -H "Content-Type: application/json" -H "Origin: https://$D" -H "X-Forwarded-For: 203.0.113.$i" \
  -d '{"email":"r3-check@example.com","password":"wrong-password-123"}'; done; echo
```
Then, in a browser: register, upload a short clip, open the result, and check that accounts and results survive a VM restart.

## Operations
- Scripts in `deploy/`: `status.sh` (read-only), `backup.sh` (stops the backend for about a minute and archives the data volume) and `redeploy.sh <commit>` (fast-forward only, then rebuild). Copy `deploy/deploy.env.example` outside the repository, fill it in, and load it first:
  ```bash
  set -a; . ~/deploy.env; set +a
  WAIT_SECONDS=600 bash deploy/redeploy.sh <commit>
  ```
  `backup.sh` and `redeploy.sh` refuse while an analysis, 9:16 export or comparison is queued or running; `WAIT_SECONDS` waits for it first. A job uploaded in the last second before the backend stops can still be cut off.
- Update by hand: `git pull && git lfs pull && docker compose up -d --build`.
- Logs: `docker compose logs --tail 200 backend` (or `web`).
- Stop: `docker compose down`. The data volume (accounts, uploads, results) is kept.
- The data volume holds emails and password hashes. Back it up regularly, and keep the copies private and out of Git.
