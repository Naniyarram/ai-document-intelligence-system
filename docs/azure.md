# Azure Container Apps deployment checklist

This is an unexecuted deployment plan for existing Azure resources. No subscription is selected. Manual deployment in .github/workflows/ci.yml updates existing apps and never provisions infrastructure.

## Before rollout

- [ ] Choose region, data classification, retention and deletion policy. Keep the API and Chroma private. Put authentication, workspace assignment, body limits and rate limits at ingress. Never trust an arbitrary client-supplied identity header. Strip X-Workspace at the gateway and inject a stable high-entropy value per authenticated workspace. Treat it as a bearer capability. The UI creates transient session IDs. Bind them to authenticated identities before multi-user rollout. Reviewer names are self-reported.
- [ ] Create an ACR and a Container Apps environment with private networking. Give app managed identities AcrPull and the minimum Key Vault secret permissions. Use Key Vault references for model keys and REDIS_URL. Never bake .env into an image. Allow explicitly approved provider egress only.
- [ ] Configure Azure Managed Redis or a compatible service supporting the Celery Redis transport, persistence and no eviction. Check database selection and cluster compatibility. Use rediss with certificate verification and URL-encoded credentials. Restrict broker access. The queue transports opaque IDs. Monitor stale jobs after broker loss, timeouts or disk failures.
- [ ] Mount the same persistent Azure Files share at /app/data/store in all three apps. Set STORE_DIR accordingly. Grant UID 1000 write access and verify atomic rename, latency and backup recovery. Restrict access to raw files, revisions, reviews and events. Deletion from the index does not erase originals. Container-local temporary storage cannot hold durable records.
- [ ] Run a single private Chroma 1.5.9 server backed by a durable block disk mounted at /data, for example on a VM with an Azure managed disk. Keep one writer and never mount embedded SQLite over concurrent replicas or SMB. Snapshot and test restores. Configure CHROMA_HOST, CHROMA_PORT and CHROMA_SSL for the internal TLS endpoint. Test heartbeat from each app. Ensure the same embedding model and version on workers and readers. Reindex into fresh collections when changing models.
- [ ] Set REQUIRE_WORKSPACE=true, ALLOW_EXTERNAL_TEXT=false and ALLOW_EXTERNAL_VISION=false initially. Pre-cache embedding and reranking models or use LOCAL_HASH_EMBEDDINGS=1 and DISABLE_RERANKER=1 for an offline demonstration. Confirm OCR language packs. Review privacy terms and quotas before enabling hosted calls. Apply consistent configuration and separate credentials per workload.
- [ ] Configure three single-container apps with the commands below. Start with one replica each and measure RAM under realistic documents. Keep worker concurrency at one initially. Drain jobs before updating a worker revision. Give Celery time for warm SIGTERM shutdown and test redelivery. Use sticky UI sessions. Check storage ownership on every revision.

| App | Command and arguments | Probes |
| --- | --- | --- |
| API | `uvicorn api.main:app --host 0.0.0.0 --port 8080` | GET /health and /ready on 8080 |
| Worker | `python -m celery -A src.jobs:app worker --concurrency=1` | No ingress. Check worker heartbeat and submit a synthetic canary |
| UI | `streamlit run app.py --server.address=0.0.0.0 --server.port=8501` | GET /_stcore/health |

## Release and rollback

- [ ] Create a protected GitHub environment named `azure-production` requiring human review. Configure federated OIDC, scoped ACR push and update rights on the three apps. Supply environment variables AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, ACR_NAME, API_APP, WORKER_APP and UI_APP. Verify the application names correspond to the commands above.
- [ ] Only an explicitly authorized manual workflow dispatch on main can reach the rollout job. Lint, pytest, container build, stack smoke and Trivy must pass first. Confirm artifact size, registry capacity and current Azure CLI Container Apps support. Review the exact SHA before approving. The action uploads a tested image and changes image tags only.
- [ ] Verify probes, upload, duplicate handling, retrieval, citations, revision isolation, review history, secret rotation and backup restore in staging. Inspect latency and rate limits. A successful image update does not establish availability.
- [ ] Save previous image digests and configuration. On failure drain work, restore previous compatible revisions, check pending jobs and validate data before reopening traffic. Retain old vector indexes until rollback is complete.

## Security release gate

The local dependency scan flagged ChromaDB 1.5.9 (PYSEC-2026-311, 3813, 3814 and 3815) and orjson 3.13.0 (PYSEC-2026-4403 through 4406). No fixed version was listed by the public package index during validation. Restrict network access, isolate document processing, review advisories and upgrade to verified fixes before production use. The CI scanner excludes unfixed findings from its failure threshold, so this review remains necessary. The local scan covered installed PyPI distributions except CPU-specific torch and torchvision wheels, the spaCy model and the test-only redislite package. It does not establish image security.
