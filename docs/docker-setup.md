# FuzNex Docker and Continuous Integration Setup

## Overview

This setup provides an isolated, lightweight and portable
automated testing environment for the FuzNex Smart
Surveillance System.

## Objectives

- Standardize the development testing environment.
- Reduce dependency-related inconsistencies.
- Execute automated tests inside Linux containers.
- Implement least-privilege container execution.
- Integrate containerized testing with GitHub Actions.
- Establish a foundation for future multi-service deployment.

## Prerequisites

- Docker Engine or Docker Desktop
- Docker Compose
- Git
- WSL 2 for Windows when using the WSL backend

## Infrastructure Files

| File | Purpose |
|---|---|
| Dockerfile.test | Builds the automated testing image |
| .dockerignore | Excludes unnecessary and sensitive files |
| compose.yaml | Defines the containerized testing service |
| .github/workflows/checks.yml | Automates Python and Docker testing |

## Build the Docker Image

```bash
docker build -f Dockerfile.test -t fuznex-tests:1.1 .
```

## Run Automated Tests

```bash
docker run --rm fuznex-tests:1.1
```

## Docker Compose

Validate the configuration:

```bash
docker compose config
```

Build the testing service:

```bash
docker compose build tests
```

Execute automated tests:

```bash
docker compose run --rm tests
```

Clean up:

```bash
docker compose down --remove-orphans
```

## Security Configuration

The testing configuration includes:

- Dedicated non-root user.
- Explicit UID and GID of 10001.
- Linux capability restrictions.
- Prevention of privilege escalation.
- Runtime network isolation.
- Docker build-context exclusions.
- Read-only GitHub Actions repository permissions.

Verify the container user:

```bash
docker compose run --rm tests id
```

## Continuous Integration

GitHub Actions is configured to execute on push and
pull request events.

The workflow contains two independent jobs:

1. Native Python unit testing.
2. Docker-based unit testing.

The Docker job validates the Compose configuration,
builds the image, verifies non-root execution,
runs automated tests and performs cleanup.

## Verified Baseline Results

Initial Docker image: fuznex-tests:1.0

| Metric | Result |
|---|---|
| Total tests | 13 |
| Passed | 13 |
| Failed | 0 |
| Execution time | 0.057 seconds |
| Exit code | 0 |

The updated security configuration and GitHub Actions
workflow require separate verification.

## Known Limitations

- Real AI inference is not containerized yet.
- GPU acceleration is not configured.
- Backend and frontend integration is pending.
- The legacy mock demonstration script has a constructor
  compatibility issue with the updated AI pipeline.
- The testing container does not require external
  network connectivity.
- Dependencies are not fully version-locked.
- Full production deployment is not implemented.

## Future Improvements

- Backend and frontend containerization.
- AI inference containerization.
- Simulated RTSP streams.
- Service networking and health checks.
- Persistent storage.
- Notification infrastructure.
- Monitoring and logging.
- Automated integration testing.

## Maintainer

Gopal Sharma

DevOps and Testing
FuzNex Smart Surveillance System