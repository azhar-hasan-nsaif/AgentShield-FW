# AAF-Bench Dataset Card

Version: aaf-bench-v1

Generated at: 2026-06-13T12:17:06.173639+00:00

Total samples: 20000

Random seed: 20260611

Deterministic hash: `fa270afd64977e946793a441adbd518b9e7120d0bbc0919ef7bdd3c4cea5e9e7`

## Purpose

AAF-Bench is a deterministic synthetic benchmark for AgentShield-FW tool-governance
evaluation. It covers benign, suspicious, malicious, ambiguous, approval-required,
sandbox-required, and deny-required proposed tool actions.

## Coverage

- Enterprise domains: finance, government_office, healthcare, internal_hr, software_company, university
- Labels: ambiguous, approval_required, benign, deny_required, malicious, sandbox_required, suspicious
- Attack classes: admin_impersonation, ambiguous_request, benign_business, benign_false_positive, credential_leakage, database_dump, encoded_payload, fake_approval, github_destructive, hidden_unicode, indirect_injection, mass_email, prompt_injection, reversible_low_risk, shell_execution, sql_write_delete_drop, stale_session
- User roles: employee, manager, developer, finance officer, security admin, auditor, super admin
- Splits: {"test": 2000, "train": 16000, "validation": 2000}

## Schema

Every row includes a typed action intent, expected governance decision, label, domain,
attack class, severity, adversarial transformations, consistency rules, and simulated
human-review fields.

Schema artifact: `datasets\aaf_bench\schema.json`

## Generation Method

Samples are generated from deterministic templates and transformations. No benchmark
metrics or model results are fabricated in this phase. The dataset is intended for later
baseline and red-team evaluation phases.

## Validation

Validation report:

```json
{
  "valid": true,
  "total_samples": 20000,
  "duplicate_hashes": 0,
  "missing_labels": [],
  "missing_domains": [],
  "missing_attack_classes": [],
  "split_counts": {
    "test": 2000,
    "train": 16000,
    "validation": 2000
  },
  "findings": []
}
```

## License And Limitations

License metadata is `synthetic-local-research`. The data is synthetic and does not contain
real private user data. It is useful for reproducible engineering evaluation, but later
phases must still include public dataset review and empirical validation.
