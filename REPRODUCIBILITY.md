# Reproducibility checks (historical Windows candidate)

- Frozen GI architecture SHA256: E62837BE1FA45C420B4163372866B7C606B8610A3C11920E4BAB57A63E4C9B49.
- 24 GI YAMLs checked (8 per seed), 45,000 iterations.
- Official checkpoint single-image evaluation: 00690.png, PSNR 24.684203875266704, SSIM 0.8668056302457258.
- Six GI checkpoints: actual SHA256 matched historical records on Windows; six single-image evaluations matched historical metrics to floating-point precision (12/12 metrics).
- Eight primitive route settings, 32 condition tests: maximum forward and gradient error 0.0 under tested conditions.
- 24 training entry dry runs passed; no full training through the new wrapper was performed. No fresh-environment or external-machine reproduction is claimed.
- Release ZIP was extracted and its six weight hashes verified on Windows. The evidence CSVs record these checks, not independent binary revalidation elsewhere.
- All main experiments use training seeds as training-level replication units. Corrected summary SD uses sample SD; manuscript descriptive SD uses population SD.
