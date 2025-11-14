#!/bin/bash

# Find all files, sort by modification time, and commit them with adjusted dates
find . -type f -not -path './.git/*' -printf '%TY-%Tm-%Td %TH:%TM:%TS %p\n' | sort | while read date time path; do
  # Calculate commit date as file mtime - 14 days
  commit_date=$(date -d "$date $time -14 days" +"%Y-%m-%dT%H:%M:%S")
  echo "Adding $path with commit date $commit_date"
  git add "$path" 2>/dev/null || continue  # Skip if cannot add (ignored)
  git commit -m "Add $path" --date="$commit_date" 2>/dev/null || echo "Failed to commit $path"
done