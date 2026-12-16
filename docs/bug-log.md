# FuzNex Bug Log

## FUZ-BUG-001

### Title

Legacy mock demonstration fails during pipeline initialization.

| Field | Details |
|---|---|
| Module | AI / Mock Integration |
| Severity | Medium |
| Priority | High for mock demonstration |
| Reported by | Gopal Sharma |
| Assigned module owner | Harsh |
| Status | Open |
| Environment | Windows 11, Python 3.11 |

### Steps to Reproduce

Execute from the repository root:

```bash
python scripts/demo_mock.py
```

### Expected Result

Synthetic mock templates should load successfully.

### Actual Result

```text
TypeError: SFacePipeline.__init__() missing 3 required
positional arguments: 'config', 'detector', and 'recognizer'
```

### Root Cause

RecognitionSystem is an alias for SFacePipeline.

The legacy demonstration script initializes RecognitionSystem
without the mandatory configuration, detector and recognizer
arguments.

The script also calls load_templates(), which is not
implemented by the current SFacePipeline class.

### Proposed Resolution

Update the mock demonstration to use the current AI interface
or the existing mock template provider after coordinating
with the AI module owner.

### Impact

The legacy demonstration cannot execute successfully.

The existing 13 automated tests passed independently inside
the initial Docker testing container.

### Resolution Status

Pending coordination with the AI module owner.