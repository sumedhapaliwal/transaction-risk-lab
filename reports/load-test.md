# Service load test

200 requests per row against one local server process on Windows 11 (AMD64), client on the same machine, 2026-12-27 UTC. One run; indicative only, not a capacity claim.

| Request | Concurrent clients | p50 ms | p95 ms | Requests per second |
| --- | ---: | ---: | ---: | ---: |
| GET /health | 1 | 0.8 | 1.2 | 1116 |
| GET /health | 4 | 2.0 | 2.8 | 1935 |
| GET /health | 16 | 8.2 | 12.8 | 1765 |
| GET /alerts (50) | 1 | 19.2 | 24.7 | 50 |
| GET /alerts (50) | 4 | 67.9 | 79.5 | 57 |
| GET /alerts (50) | 16 | 305.5 | 379.5 | 52 |
| POST /score (one event) | 1 | 17.2 | 20.1 | 57 |
| POST /score (one event) | 4 | 70.8 | 82.6 | 55 |
| POST /score (one event) | 16 | 293.0 | 320.5 | 54 |
