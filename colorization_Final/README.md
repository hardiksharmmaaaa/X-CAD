# X-CAD application

Start with the [repository README](../README.md) for local setup and verification.
See [deployment/README.md](deployment/README.md) for the Docker backend and Vercel frontend.

The application includes the audited seed-42 pocketknife scratch and wrench
transfer models, the generic STCray model and the earlier knife comparison model.
`backend/app/model_registry.json` pins the specialist checkpoint hashes.
`deployment/assets.json` pins every packaged model and gallery asset.

The gallery contains five curated knife CT views, five curated wrench CT views,
and up to twenty X-ray images with the corresponding available masks. The original
full datasets, reports and experiments remain in the original checkout/branches.

Use `start.bat` on Windows after dependency installation, or the explicit commands
in the repository README. The existing `docker-compose.yml` mounts this folder;
the deployment compose file instead builds a portable backend with its assets baked in.
