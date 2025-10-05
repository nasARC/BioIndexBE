#!/bin/bash
cd /nasarc/BioIndex
docker compose down && docker compose pull && docker compose up -d
