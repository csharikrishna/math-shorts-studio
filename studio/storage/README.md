# `studio/storage/` — Persistent Job Store & Dependency-Aware Artifact Cache

Manages SQLite-backed build telemetry, content-addressed step caching, and source-file invalidation fingerprints.

| File | Role |
|---|---|
| `cache.py` | `JobStore`, `DependencyCache`, content hashing (`content_hash`), and `DEPENDENCY_GROUPS` source-file hashers (`compute_dependency_hashes`) |
