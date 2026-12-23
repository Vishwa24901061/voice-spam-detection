# Dataset Labels & Documentation

## `datasets/processed/synthetic_dev_dataset.csv`

> **IMPORTANT:** This file contains **synthetic development and testing data only**.
> It is **NOT** a real-world collected dataset of phone calls and must not be
> presented as real-world validation evidence in final claims.

### Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `text` | string | Synthetic utterance or short conversation transcript (English). |
| `label` | int (`0` or `1`) | `0` = benign / normal conversation, `1` = suspicious / scam-related conversation. |
| `category` | string | High-level scenario tag (e.g., `otp_request`, `payment_scam`, `impersonation`, `benign_banking`, `benign_everyday`). |
| `source` | string | Explicitly marked `synthetic_dev` for every row. |

### Known Limitations

- English-only coverage; does not cover regional languages or code-switching.
- Small sample count (120 synthetic examples) intended only for pipeline verification, unit testing, and baseline experimentation.
- Real-world deployment requires lawfully collected, consented, anonymised transcripts with a separate deduplicated test set and evaluation across speaker demographics, noise conditions, and unseen scam scripts.
