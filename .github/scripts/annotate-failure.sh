#!/usr/bin/env bash
# Usage: annotate-failure.sh TITLE LOGFILE
#
# Print the decisive lines of LOGFILE as one GitHub "::error::" annotation.
# Annotations of a public repository can be read without signing in, the full
# job log cannot, so this is what makes a failed run readable from outside.
set -u

title="${1:-failure}"
log="${2:-}"

if [ -z "$log" ] || [ ! -s "$log" ]; then
  printf '::error title=%s::failed before anything was logged\n' "$title"
  exit 0
fi

pattern='error:|Error:|ERROR|FAILED|fatal:|undefined reference|No match for argument|command not found|checksum mismatch|cannot find|No such file|Unsupported options|\*\*\* '
text="$(
  {
    grep -aE -- "$pattern" "$log" | tail -n 8
    printf -- '--- last lines ---\n'
    tail -n 4 "$log"
  } | sed -e 's/\x1b\[[0-9;]*m//g' | cut -c1-240
)"

# Workflow-command escaping: percent first, then line breaks.
text="${text//'%'/%25}"
text="${text//$'\r'/%0D}"
text="${text//$'\n'/%0A}"
printf '::error title=%s::%s\n' "$title" "$text"
