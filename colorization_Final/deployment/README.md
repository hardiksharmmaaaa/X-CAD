# Deploy the final demo

## 1. Publish the branch when ready

From the separate `demo-deploy` checkout:

```sh
git push -u origin demo-deploy
```

This publishes only the new branch. Do not merge its app-only tree into the research
branch unless you intend to change that branch's file layout. Historical commits
still contain the research code; this is not a history rewrite.

## 2. Build the portable Python backend

From `colorization_Final/`:

```sh
docker build -f deployment/Dockerfile -t xcad-backend .
docker run --rm -p 8000:8000 -e CORS_ORIGINS=http://localhost:3000 xcad-backend
```

Or run `docker compose -f deployment/compose.backend.yml up --build -d`.
The image contains the source, all four checkpoints and the displayed gallery assets.
It requires no host-directory mounts and verifies asset hashes during the build.
The image uses CPU PyTorch and a non-root user. The service listens on `$PORT`
(default 8000), with a `/health` endpoint. Use a host with sufficient RAM for
PyTorch and loaded models; start with 2 GiB or more and measure actual use.

Any Docker host can run this image. Configure HTTPS on the public backend endpoint.
Set `CORS_ORIGINS` to the exact frontend origin, for example
`https://your-project.vercel.app`. Multiple origins are comma-separated, without
trailing slashes. Add preview deployment origins explicitly when using previews.
CORS controls browser access, not authentication; this demo API is public.

Confirm `/health`, `/models`, and `/sample-images` respond before deploying the frontend.
`/models` should show all four models as available. The backend must remain running
for your professor to perform inference; an idle/sleeping host may have a slow first request.

## 3. Deploy the frontend on Vercel

Import the GitHub repository and configure:

| Setting | Value |
| --- | --- |
| Production branch | `demo-deploy` |
| Root directory | `colorization_Final/frontend` |
| Framework preset | Next.js |
| Node.js version | 22.x |
| Install command | `npm ci` |
| Build command | `npm run build` |
| Output directory | Leave the framework default; do not select a static export |
| `API_BASE_URL` | Public backend HTTPS origin, no trailing slash |
| `NEXT_PUBLIC_API_URL` | Same public backend HTTPS origin, no trailing slash |

Set both variables before building. Redeploy after changing either one, because
`NEXT_PUBLIC_API_URL` is embedded in the browser bundle at build time. Never put
credentials in it. The backend's `CORS_ORIGINS` must include the Vercel site origin.

Browser image uploads and inference results go directly to the backend when
`NEXT_PUBLIC_API_URL` is set, avoiding Vercel's function request/response size limits.
The frontend still proxies small metadata requests using `API_BASE_URL`.
Local development can leave `NEXT_PUBLIC_API_URL` unset to use same-origin proxies.

The professor only needs the Vercel website link. Test the knife and wrench gallery,
an uploaded image, and PNG download from that URL before sharing it.

## Local validation and limitations

Run `python deployment/verify_assets.py` from `colorization_Final/` to check the package.
Backend regression tests require `httpx`; see the root README.
Docker must be installed to build and run the container. Local Python tests do not
prove the Linux image builds; run the Docker commands above on a Docker-capable host.

The source package includes older training helpers for reference, but this branch
does not include full training datasets. Source checkpoint/report paths in the
model metadata describe provenance in the research branch, not runtime dependencies.
