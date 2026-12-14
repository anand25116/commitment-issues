#!/usr/bin/env bash
# Pull 2025-26 commit subjects + changed file names from repos that use Conventional Commits.
set -euo pipefail
mkdir -p logs && cd logs
for r in vuejs/core vitejs/vite angular/angular nestjs/nest microsoft/vscode-eslint withastro/astro sveltejs/kit prisma/prisma; do
  d=${r/\//_}
  [ -d "$d" ] || git clone -q --filter=blob:none --no-checkout --shallow-since=2025-01-01 "https://github.com/$r" "$d"
  git -C "$d" log --since=2025-01-01 --no-merges --no-renames --name-only --format='@@@%H%x1f%aI%x1f%s' > "$d.log"
  echo "$r $(grep -c '^@@@' "$d.log") commits"
done
