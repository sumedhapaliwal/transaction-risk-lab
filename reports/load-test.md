# Service load test

200 requests per row against one local server process on Windows 11 (AMD64), client on the same machine, 2026-12-27 UTC. One run; indicative only, not a capacity claim.

| Request | Concurrent clients | p50 ms | p95 ms | Requests per second |
| --- | ---: | ---: | ---: | ---: |
| GET /health | 1 | 1.1 | 2.3 | 779 |
| GET /health | 4 | 2.3 | 3.6 | 1635 |
| GET /health | 16 | 9.3 | 15.1 | 1566 |
| GET /alerts (50) | 1 | 18.8 | 21.8 | 52 |
| GET /alerts (50) | 4 | 64.6 | 77.0 | 60 |
| GET /alerts (50) | 16 | 309.0 | 380.3 | 51 |
| POST /score (one event) | 1 | 17.6 | 20.5 | 55 |
| POST /score (one event) | 4 | 74.4 | 87.9 | 52 |
| POST /score (one event) | 16 | 309.6 | 331.4 | 51 |
