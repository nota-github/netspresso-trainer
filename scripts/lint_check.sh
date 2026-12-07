#!/bin/bash
# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

cd "$(dirname ${0})/.."
python -m ruff check src/netspresso_trainer --fix