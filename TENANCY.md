# Central LearnerTutors rollout

1. Keep one Uvicorn worker and one authenticated request boundary. Resolve the existing Moodle key against a local operator-managed registry before reading any request body. Reject unknown and disabled sites.
2. Carry the selected site through async calls and executors. Partition configuration, signing, Chroma, files, jobs, locks, retrieval caches, metrics and cleanup. Keep course checks inside each partition.
3. Exercise the API with overlapping synthetic sites, real local Chroma and deterministic offline provider doubles. Gate deployment on isolation checks. No production content or service changes during development.

## Contract

The existing Moodle plugin sends X-RAG-API-Key for API, illustration and file requests. Give each site a different key in its existing Server API key setting. Do not send a tenant selector. The registry is authoritative and no legacy RAG_API_KEY fallback is accepted. Only health and a count-free aggregate readiness probe are public. GET /ready with a site key returns that site's chunk count. No tenant metadata is returned for unauthenticated keys.

Use a permanent unique slug per site. No slug recycling, including after disabling a site. The SQLite registry is outside writable storage and contains only key hashes and policy. Keep it root-owned and readable by the service group. Every site's files live under storage/tenants/SLUG, including a separate Chroma directory, configuration, figures, blueprints, jobs, generated downloads and illustrations. Provider keys use Fernet with a different key per slug derived from the backend master. Preserve that master across Moodle API key rotations. Rotation invalidates outstanding signed links and actions. Global provider keys are ignored. Use OpenAI only in production, with no fallback.

Default limits are eight simultaneous HTTP requests and four queued indexing jobs per site, subject to the global indexing queue setting. The pool and service CPU, memory and disk remain shared. No hard per-site disk or spending quota. Use separate provider projects with budget alerts. Disable stops new authenticated requests. Drain in-flight work before maintenance because admitted requests and jobs may finish. Disabled sites retain their data and skip periodic sweeps until enabled. The API trusts each authenticated Moodle site to enforce its own user roles.

## Local verification

Run `python -B -m pytest -q tests/api/test_tenants.py` from the backend directory using the project environment. Tests use synthetic text and DOCX with real embedded Chroma, offline embeddings and generation. No external AI requests. The original eval/test_docs PDF corpus is excluded by upstream Git and is unnecessary for this suite.

## Deployment gate — separate approval required

1. Finish the existing Phase 4 HTTPS procedure on the original empty service first. Its root validation expects the old service key and anonymous indexed_chunks. Do not connect Moodle content yet. Keep the allowlist at the verified staging source. Later sites need their own approved single source IP rules. Never route sites by source address.
2. Confirm a restorable backup, zero existing documents and no pending uploads. Pause submissions. Stop only learnertutors-https.service if deployed and learnertutors.service. Snapshot the whole protected application directory, including .env, storage and original code, to a root-only location. Retain the Phase 3B recovery material. Do not change the venv, service definition, port 8030, proxy trust or shared configurations.
3. Verify the reviewed archive checksum before extraction into an empty root-only working directory. Install only its inner app/ package as /opt/learnertutors/app/app with the original ownership and read permissions, keeping the old package outside the import path. Keep /opt/learnertutors/app/storage writable only by learnertutors. Use the original venv. The registry goes in /opt/learnertutors/app/tenant-registry.sqlite. Never place exported keys in the repository.

Root CLI examples after cutover approval, in a private administrative session. The output paths must be new files. Transfer their contents through the approved secret manager only.

```bash
cd /opt/learnertutors/app
py=/opt/learnertutors/venv/bin/python
"$py" -B -m app.tenants create staging --out /root/lt-staging.key
chown root:learnertutors tenant-registry.sqlite
chmod 0640 tenant-registry.sqlite
"$py" -B -m app.tenants create validation --out /root/lt-validation.key
```

4. Start only learnertutors.service. Confirm loopback 8030, health, count-free readiness and 401 for missing, unknown and former server keys. Confirm authenticated readiness for each site. For a clean service use `/usr/bin/python3 -IB deployment/check_sites.py /root/lt-staging.key /root/lt-validation.key` from the extracted operator directory. It logs no keys and does not change data. Recheck cross-tenant retrieval, file, job, configuration and deletion boundaries with synthetic material on the target before real content. Start the existing HTTPS unit and test 8443 from the approved Moodle source. Use only staging credentials in staging. Never install or upgrade the plugin for tenant selection. After synthetic cleanup disable validation. Leave autostart unchanged.
5. Securely back up registry, all site storage and separately escrow the master key. Protect original rollback files. Issue separate eLearn and ODL credentials only when those sites are authorised.

Independent operator actions, not a deployment script

```bash
"$py" -B -m app.tenants disable validation
"$py" -B -m app.tenants limits staging --limit 8 --queue 4
"$py" -B -m app.tenants rotate staging --out /root/lt-staging-next.key
# Update the staging secret through the existing plugin. Old credentials stop working immediately.
```

## Rollback

On any leak or validation failure stop onboarding and the dedicated proxy and backend. Preserve the failed deployment, registry, site storage and logs securely. Restore the matched original single-site app and .env with its empty storage, leaving tenant data quarantined. Keep every Moodle site disconnected. Restart only the original API and check loopback health, original readiness and authentication. Never expose the legacy shared key to multiple sites or merge their collections. Reopen the proxy only when the approved single-site boundary is restored. No host-wide restore or shared service restarts.
