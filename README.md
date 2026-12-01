<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Causal Inference — ATE/ATT & Propensity (IPW/AIPW) in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-causal/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-causal/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-causal/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-causal?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/causal/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-causal</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **causal treatment-effect
estimation** to DuckDB/SQL: average treatment effects (ATE) by inverse-
probability weighting, regression adjustment, and the doubly-robust AIPW
estimator; the average treatment effect on the treated (ATT); and per-row
propensity scores — backed by [scikit-learn](https://scikit-learn.org/) and
[statsmodels](https://www.statsmodels.org/) (both BSD/permissive licensed).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/causal/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'causal' AS causal (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-causal@v0.5.0 vgi-causal-worker'
);

-- Average treatment effect by IPW, regression adjustment, and doubly-robust
-- AIPW.
WITH cohort AS (
  SELECT
    g                                                   AS id,
    (g - 30)::DOUBLE / 10.0                             AS x,
    CASE WHEN (
      (g * 7 + 3) % 10
    ) < 5 + 3 * sign(g - 30) THEN 1 ELSE 0 END AS t,
    5.0 * (
      CASE WHEN ((g * 7 + 3) % 10) < 5 + 3 * sign(g - 30) THEN 1 ELSE 0 END
    )
      + 2.0 * ((g - 30)::DOUBLE / 10.0)                 AS y
  FROM generate_series(0, 60) AS s(g)
)
SELECT method, round(estimate, 2) AS estimate FROM causal.main.ate(
  (SELECT t, y, x FROM cohort),
  treatment := 't',
  outcome := 'y'
) ORDER BY method;

-- Average treatment effect on the treated (ATT).
WITH cohort AS (
  SELECT
    g                                                   AS id,
    (g - 30)::DOUBLE / 10.0                             AS x,
    CASE WHEN (
      (g * 7 + 3) % 10
    ) < 5 + 3 * sign(g - 30) THEN 1 ELSE 0 END AS t,
    5.0 * (
      CASE WHEN ((g * 7 + 3) % 10) < 5 + 3 * sign(g - 30) THEN 1 ELSE 0 END
    )
      + 2.0 * ((g - 30)::DOUBLE / 10.0)                 AS y
  FROM generate_series(0, 60) AS s(g)
)
SELECT round(estimate, 2) AS att FROM causal.main.att(
  (SELECT t, y, x FROM cohort),
  treatment := 't',
  outcome := 'y'
);

-- Which estimators does the ate function emit, and which are doubly-robust?
SELECT method, doubly_robust
FROM causal.main.methods
WHERE function_name = 'ate'
ORDER BY method;
```

## Documentation

- **[Orchard: Causal Inference — ATE/ATT & Propensity (IPW/AIPW)](https://query.farm/products/orchard/connectors/causal/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/causal/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make check      # everything CI runs: lint, unit tests, SQL tests
make test-unit  # unit tests only
make test-sql   # end-to-end DuckDB sqllogictest over each transport
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
