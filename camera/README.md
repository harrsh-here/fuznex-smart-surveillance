# Camera Module - Gopal Sharma

## Overview

The camera module is a component of the FuzNex Smart
Surveillance System responsible for camera connectivity,
video frame acquisition, performance benchmarking, and
stream stability testing.

## Module Responsibilities

- Provide frames, camera IDs and timestamps through an
  agreed interface.
- Start with one local webcam or temporary phone input.
- Research multi-camera inputs without making them a
  prerequisite for the first working pilot.

## Current Implementation

- Smartphone camera integration using an HTTP video stream.
- Real-time video frame acquisition using OpenCV.
- Camera performance benchmarking.
- Continuous stream stability testing.
- Centralized environment-based configuration.
- Dependency version management.
- Camera resource cleanup and basic error handling.

## Directory Structure

```text
camera/
├── README.md
├── config.py
├── requirements.txt
├── test_camera.py
├── camera_performance.py
└── stability_test.py
```

## File Description

| File | Description |
|---|---|
| config.py | Loads centralized camera configuration |
| requirements.txt | Contains required Python dependencies |
| test_camera.py | Tests camera connectivity and live streaming |
| camera_performance.py | Measures FPS and frame-read failures |
| stability_test.py | Evaluates continuous stream stability |

## Prerequisites

- Python 3.11 (development environment)
- Smartphone with IP Webcam application
- Computer and smartphone connected to the same network
- Active HTTP camera stream

## Installation

Run the following command from the project root:

```powershell
python -m pip install -r .\camera\requirements.txt
```

## Environment Configuration

Create a local environment file using the provided template:

```powershell
Copy-Item .env.example .env
```

If a local .env file already exists, update it instead of
overwriting it.

Configure the camera stream URL inside the .env file:

```env
CAMERA_URL=http://YOUR_CAMERA_IP:8080/video
```

Replace YOUR_CAMERA_IP with the actual IP address displayed
by the camera application.

The actual .env file is excluded from version control.

## Usage

Run all commands from the project root directory.

### 1. Camera Connectivity Test

```powershell
python .\camera\test_camera.py
```

Displays the live camera stream.

Press Q to exit.

### 2. Camera Performance Test

```powershell
python .\camera\camera_performance.py
```

Measures camera performance over approximately 30 seconds.

Metrics:

- Test duration
- Successfully received frames
- Average FPS
- Frame-read failures

### 3. Camera Stability Test

```powershell
python .\camera\stability_test.py
```

Evaluates camera stream stability over approximately
10 minutes, with progress reports every 60 seconds.

Press Q to stop the test manually.

## Previous Experimental Results

Camera source: Smartphone using IP Webcam
Stream protocol: HTTP
Frame resolution: 640 x 480

| Metric | Performance Test | Stability Test |
|---|---:|---:|
| Duration | 30.06 seconds | 600.04 seconds |
| Frames received | 451 | 8948 |
| Average FPS | 15.00 | 14.91 |
| Frame-read failures | 0 | 0 |

These results were obtained using the original camera
scripts before configuration and code refactoring.

Live validation of the refactored scripts is pending.

## Security and Configuration

- Camera URLs are managed through environment variables.
- Local environment files are excluded from Git.
- No hardcoded camera IP addresses are required.
- Only authorized camera streams should be used.
- Raw surveillance footage must not be committed.

## Known Limitations

- Currently tested with a single smartphone camera.
- Performance depends on network conditions.
- Automatic reconnection is not implemented.
- Blocking camera reads may extend the test duration.
- RTSP compatibility has not yet been validated.
- Camera ID and timestamp interface integration is pending.

## Future Enhancements

- Simulated RTSP streams for independent testing.
- Docker-based deployment.
- Integration with AI and backend modules.
- Automatic stream reconnection.
- Camera health monitoring.
- Multi-camera support when required.

## Maintainer

Gopal Sharma

Role: DevOps and Testing

Project: FuzNex Smart Surveillance System