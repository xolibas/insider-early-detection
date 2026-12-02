"""
CERT r4.2 dataset loader skeleton.

This module provides a skeleton for loading the CERT Insider Threat dataset
(not included, user downloads it from https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247).

The CERT dataset contains:
- logon.csv: Logon/logoff events
- device.csv: USB device connect/disconnect events
- file.csv: File operations
- email.csv: Email activity
- http.csv: Web browsing activity

Stage assignment is not included in the original dataset and must be inferred
or manually labeled based on the insider scenario descriptions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple
from dataclasses import dataclass
import warnings

from .model import Event, Resource, SystemConfig


@dataclass
class CERTConfig:
    """Configuration for CERT dataset loading."""
    data_dir: Path
    version: str = "r4.2"

    load_logon: bool = True
    load_device: bool = True
    load_file: bool = True
    load_email: bool = True
    load_http: bool = True

    start_date: Optional[str] = None
    end_date: Optional[str] = None


@dataclass
class CERTScenario:
    """
    Insider scenario from CERT dataset.

    The scenarios are described in the dataset documentation:
    - Scenario 1: User who did not previously use removable drives starts using them
    - Scenario 2: User begins logging in after hours and accessing new files
    - Scenario 3: User starts sending attachments to external addresses
    - etc.
    """
    scenario_id: int
    user_id: str
    description: str

    # Stage assignment (must be inferred or manually labeled)
    # Format: {date: stage} where stage is 0-4
    stage_labels: Optional[Dict[str, int]] = None


def load_cert_dataset(config: CERTConfig) -> Tuple[List[Event], Dict[str, Resource], List[CERTScenario]]:
    """
    Load CERT dataset and convert to Event format.

    THIS IS A SKELETON - actual loading requires the dataset files.

    Args:
        config: Configuration specifying data directory and options

    Returns:
        events: List of events in the standard format
        resources: Dict mapping resource_id -> Resource
        scenarios: List of known insider scenarios

    Raises:
        FileNotFoundError: If dataset files are not found
        NotImplementedError: This is a skeleton implementation
    """
    raise NotImplementedError(
        "CERT dataset loading is not implemented. "
        "Download the dataset from https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247 "
        "and implement the loading logic."
    )


def _load_logon_events(filepath: Path) -> List[Event]:
    """
    Load logon.csv and convert to events.

    Columns: id, date, user, pc, activity
    Activity: Logon, Logoff

    Maps to: Event(t=date, u=user, r=pc, a='read', is_off_hours=...)
    """
    raise NotImplementedError()


def _load_device_events(filepath: Path) -> List[Event]:
    """
    Load device.csv and convert to events.

    Columns: id, date, user, pc, activity
    Activity: Connect, Disconnect

    Maps to: Event with action based on context (copy if file transfer follows)
    """
    raise NotImplementedError()


def _load_file_events(filepath: Path) -> List[Event]:
    """
    Load file.csv and convert to events.

    Columns: id, date, user, pc, filename, activity
    Activity: File Open, File Write, File Copy, File Delete

    Maps to: Event(t=date, u=user, r=filename_hash, a='read'/'copy'/'archive')
    """
    raise NotImplementedError()


def _load_email_events(filepath: Path) -> List[Event]:
    """
    Load email.csv and convert to events.

    Columns: id, date, user, pc, to, cc, bcc, from, activity, size, attachments, content

    Maps to: Event with 'transfer' action if external recipient
    """
    raise NotImplementedError()


def _load_http_events(filepath: Path) -> List[Event]:
    """
    Load http.csv and convert to events.

    Columns: id, date, user, pc, url, activity, content

    Maps to: Event with 'transfer' action if upload detected
    """
    raise NotImplementedError()


def infer_stage_labels(
    events: List[Event],
    scenarios: List[CERTScenario],
    users: Set[str]
) -> Dict[str, Dict[str, int]]:
    """
    Infer stage labels for insider users based on activity patterns.

    THIS IS EXPERIMENTAL - stage labels are not provided in CERT.

    Heuristics:
    - q1 (reconnaissance): Increased file browsing, new resource access
    - q2 (collection): File copying, downloading
    - q3 (preparation): Archiving, staging data, permission changes
    - q4 (exfiltration): External transfer (email attachment, upload, USB)

    Args:
        events: All events
        scenarios: Known scenario descriptions
        users: Set of insider user IDs

    Returns:
        Dict mapping user_id -> {date: stage}
    """
    warnings.warn(
        "Stage inference is experimental and may not match the intended scenario progression. "
        "Manual labeling based on scenario descriptions is recommended."
    )

    stage_labels: Dict[str, Dict[str, int]] = {}

    for user in users:
        user_events = [e for e in events if str(e.u) == user]

        dates = sorted(set(e.t for e in user_events))

        labels = {}
        for date in dates:
            day_events = [e for e in user_events if e.t == date]

            transfers = sum(1 for e in day_events if e.a == 'transfer')
            copies = sum(1 for e in day_events if e.a == 'copy')
            archives = sum(1 for e in day_events if e.a == 'archive')

            if transfers > 0:
                labels[str(date)] = 4  # Exfiltration
            elif archives > 0:
                labels[str(date)] = 3  # Preparation
            elif copies > 2:
                labels[str(date)] = 2  # Collection
            else:
                labels[str(date)] = 0  # Normal

        stage_labels[user] = labels

    return stage_labels


# =============================================================================
# README section for CERT usage
# =============================================================================

CERT_README = """
## Using CERT r4.2 Dataset

The CERT Insider Threat Test Dataset can be used to evaluate the system on
more realistic data, though it has limitations.

### Download

Download from: https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247

Citation:
```
B. Lindauer, "Insider threat test dataset," Carnegie Mellon University,
Software Engineering Institute, 2020, doi: 10.1184/R1/12841247.
```

### Limitations

1. **No stage labels**: The dataset does not include threat stage labels (q0-q4).
   Stages must be inferred from activity patterns or manually labeled based on
   scenario descriptions.

2. **No resource confidentiality**: Files do not have explicit confidentiality
   levels. These must be assigned based on filename patterns or content analysis.

3. **Scenario descriptions only**: The dataset provides scenario descriptions
   but not precise timing of when each stage begins.

### Stage Assignment Heuristics

Based on the scenario descriptions in CERT documentation:

| Scenario | Description | Potential Stage Indicators |
|----------|-------------|---------------------------|
| 1 | Removable drive usage | q3 (preparation) -> q4 |
| 2 | After-hours access | q1 (reconnaissance) |
| 3 | Email attachments | q4 (exfiltration) |
| 4 | Cloud uploads | q4 (exfiltration) |

### Implementation Notes

To use CERT data:

1. Download and extract the dataset
2. Implement the loading functions in `ied/cert.py`
3. Assign stage labels (see `infer_stage_labels()` for heuristics)
4. Run evaluation with the loaded data

```python
from ied.cert import load_cert_dataset, CERTConfig

config = CERTConfig(data_dir=Path("path/to/cert/r4.2"))
events, resources, scenarios = load_cert_dataset(config)
```
"""
