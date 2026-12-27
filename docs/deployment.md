# Running the server on its own machine

`deploy/compose.yaml` runs everything on one Linux machine with Docker:
PostgreSQL, the PPB server (API, dashboard and detector, on CPU), and Caddy,
which gives it an `https://` address. Any provider or an on-site machine works.

## What the machine needs

- Docker with Compose and BuildKit, 4 GB of memory and 20 GB of free disk. No
  GPU. On Ubuntu's own packages that is
  `sudo apt-get install docker.io docker-compose-v2 docker-buildx`:
  `docker.io` alone has no BuildKit, and the build then stops with "the
  --mount option requires BuildKit". Docker's own packages include it.
- A domain name whose DNS `A` record points at the machine, and no `AAAA`
  record: it answers on IPv4 only. Ports 80 and 443 must be open to the
  internet. Caddy needs them to get its certificate, and phones only accept a
  server with a real one.
- The model files. They are not in git: copy `yolo11l_ppe_best.pt`,
  `yolo11l_ppe_best.metrics.json` and `yolo11n.pt` into `models/`.
  `yolo11n.pt` (5.6 MB) is Ultralytics' stock COCO model, which finds the
  person so a hard hat held in a hand doesn't pass. The server can't
  download it: without the file it starts, logs a warning, and counts a
  hard hat wherever it is in the photo.

## Setting it up

```bash
git clone https://github.com/harshitshukla-github/Project_PPE_VisionApp.git
cd Project_PPE_VisionApp
mkdir -p models                           # then copy the model files in
cp deploy/.env.example deploy/.env        # then fill it in
docker compose -f deploy/compose.yaml up -d --build
```

The first start creates the database, loads the job matrix and gets the
certificate. Then create the first admin; it asks for the password:

```bash
docker compose -f deploy/compose.yaml exec server \
  python cli.py auth create-admin --email you@example.com --name "Your Name"
```

- Dashboard: `https://<domain>/admin/`
- In the app, Settings → Backend server URL: `https://<domain>`. A build made
  with `EXPO_PUBLIC_SERVER_URL=https://<domain>` already has it, so workers
  type nothing; an address saved in Settings still wins over it.
- Health: `https://<domain>/api/v1/health`
- Logs: `docker compose -f deploy/compose.yaml logs -f server`

## Updating

```bash
git pull
docker compose -f deploy/compose.yaml up -d --build
```

New database migrations are applied before the new server starts.

## Backups

Everything worth keeping is in the database and the `photos` volume:

```bash
docker compose -f deploy/compose.yaml exec -T db \
  pg_dump -U ppb_app -d ppb --format=custom > ppb-$(date +%F).dump
```

The dump holds workers' names and check results, so store it as carefully as
the server itself. `docker compose down` keeps the volumes;
`docker compose down -v` deletes the database and the photos.

## Trying it on your own computer

Set `PPB_DOMAIN=localhost` in `deploy/.env`. Caddy then signs its own
certificate, which browsers warn about and phones refuse, so this is only for
checking that it runs.
