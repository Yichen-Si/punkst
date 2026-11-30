#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  script/test_release_https.sh [options] TARBALL [TARBALL...]

Check that the punkst binary of each Linux release tarball reads a public
PMTiles file over https on this machine. For every tarball whose CPU tier this
machine supports, bin/env-check export-pmtiles is run on a small region:

  clean        with an empty environment                       (must succeed)
  cert-file    SSL_CERT_FILE = a copy of the system CA bundle  (must succeed)
  empty-cert   SSL_CERT_FILE = an empty file    (must fail and name the certificate)
  dead-proxy   HTTPS_PROXY = a closed local port   (must fail and name the proxy)

Options:
  --url URL            PMTiles file to read (default: a public CartoScope dataset)
  --hide-system-ca     Run cert-file while the usual system CA bundle files are
                       moved aside with sudo, and add the case "no-ca" (nothing
                       set, must fail). The files are moved back afterwards.
                       Only for throw-away machines such as CI runners.
  --proxy              Add the case "proxy": read through a local tinyproxy with
                       HTTPS_PROXY set (must succeed). Needs tinyproxy installed.
  --work-dir DIR       Scratch directory (default: a new temporary directory)
  --help               Show this help

On GitHub Actions each failure is also written as an "::error::" annotation.
EOF
}

url="https://cartostore.s3.amazonaws.com/data/batch=2026_05/xenium-geo-public-dataset-collection/xenium-human-kidney-igan-bull2024-20260615-sc/genes_all.pmtiles"
# A 200 x 200 um box inside the data (x 4.7-1835, y 6.3-7952 um).
region=(--tile-size 500 --xmin 900 --xmax 1100 --ymin 4000 --ymax 4200)
# Keep in sync with the list in src/flex_io.cpp.
ca_candidates=(
  /etc/ssl/certs/ca-certificates.crt
  /etc/pki/tls/certs/ca-bundle.crt
  /etc/ssl/ca-bundle.pem
  /etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
  /etc/ssl/cert.pem
)
proxy_port=18888

hide_system_ca=0
with_proxy=0
work_dir=""
tarballs=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --url)
      url="${2:-}"; shift 2 ;;
    --hide-system-ca)
      hide_system_ca=1; shift ;;
    --proxy)
      with_proxy=1; shift ;;
    --work-dir)
      work_dir="${2:-}"; shift 2 ;;
    --help)
      usage; exit 0 ;;
    -*)
      printf 'Unknown argument: %s\n\n' "$1" >&2
      usage >&2
      exit 2 ;;
    *)
      tarballs+=("$1"); shift ;;
  esac
done

if [ "${#tarballs[@]}" -eq 0 ] || [ -z "$url" ]; then
  usage >&2
  exit 2
fi
for tarball in "${tarballs[@]}"; do
  if [ ! -f "$tarball" ]; then
    printf 'ERROR: no such tarball: %s\n' "$tarball" >&2
    exit 2
  fi
done

if [ -z "$work_dir" ]; then
  work_dir="$(mktemp -d)"
fi
mkdir -p "$work_dir"
work_dir="$(cd "$work_dir" && pwd)"

host="${url#*://}"
host="${host%%/*}"

failures=0
passed=()
skipped=()
hidden=()
proxy_pid=""

# One line for a GitHub annotation: no line breaks, no colour codes, bounded.
one_line() {
  tr '\r\n' '  ' | sed -e 's/\x1b\[[0-9;]*m//g' -e 's/%/%25/g' | cut -c1-900
}

report_failure() {
  local title="$1" detail="$2"
  failures=$((failures + 1))
  printf 'FAIL  %s\n      %s\n' "$title" "$detail"
  if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
    printf '::error title=%s::%s\n' "$title" "$(printf '%s' "$detail" | one_line)"
  fi
}

report_skip() {
  skipped+=("$1")
  printf 'SKIP  %s\n' "$1"
  if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
    printf '::notice title=skipped::%s\n' "$(printf '%s' "$1" | one_line)"
  fi
}

# The lines of a log that say what went wrong.
decisive_lines() {
  local lines
  lines="$(grep -E 'ERROR|[Ee]rror|env-check:|what\(\)' "$1" | tail -n 3 || true)"
  if [ -z "$lines" ]; then
    lines="$(tail -n 3 "$1")"
  fi
  printf '%s' "${lines//"$url"/<URL>}"
}

restore_system_ca() {
  local file
  for file in ${hidden[@]+"${hidden[@]}"}; do
    if [ -e "$file.punkst-test-hidden" ] || [ -L "$file.punkst-test-hidden" ]; then
      sudo mv "$file.punkst-test-hidden" "$file"
    fi
  done
  hidden=()
}

stop_proxy() {
  if [ -n "$proxy_pid" ]; then
    kill "$proxy_pid" 2>/dev/null || true
    wait "$proxy_pid" 2>/dev/null || true
    proxy_pid=""
  fi
}

cleanup() {
  restore_system_ca
  stop_proxy
}
trap cleanup EXIT
trap 'exit 130' INT TERM

hide_system_ca_files() {
  local file
  for file in "${ca_candidates[@]}"; do
    if [ -e "$file" ] || [ -L "$file" ]; then
      sudo mv "$file" "$file.punkst-test-hidden"
      hidden+=("$file")
    fi
  done
}

start_proxy() {
  local tinyproxy_bin tries
  tinyproxy_bin="$(PATH="$PATH:/usr/sbin:/usr/bin" command -v tinyproxy || true)"
  if [ -z "$tinyproxy_bin" ]; then
    report_failure "proxy test" "tinyproxy is not installed (for example: sudo apt-get install tinyproxy)"
    return 1
  fi
  cat > "$work_dir/tinyproxy.conf" <<EOF
Port $proxy_port
Listen 127.0.0.1
Timeout 600
Allow 127.0.0.1
MaxClients 20
ConnectPort 443
LogLevel Info
LogFile "$work_dir/tinyproxy.log"
EOF
  : > "$work_dir/tinyproxy.log"
  # Ubuntu 24.04 confines /usr/bin/tinyproxy with an AppArmor profile that lets it
  # read only /etc/tinyproxy, so it cannot open our config file. The profile is tied
  # to the installed path; a copy of the program runs without it.
  if cp "$tinyproxy_bin" "$work_dir/tinyproxy" 2>/dev/null && chmod +x "$work_dir/tinyproxy"; then
    tinyproxy_bin="$work_dir/tinyproxy"
  fi
  "$tinyproxy_bin" -d -c "$work_dir/tinyproxy.conf" > "$work_dir/tinyproxy.out" 2>&1 &
  proxy_pid=$!
  tries=0
  while ! (exec 3<>"/dev/tcp/127.0.0.1/$proxy_port") 2>/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -ge 50 ] || ! kill -0 "$proxy_pid" 2>/dev/null; then
      report_failure "proxy test" "tinyproxy did not start on port $proxy_port: $(tail -n 3 "$work_dir/tinyproxy.out" "$work_dir/tinyproxy.log" 2>/dev/null | one_line)"
      stop_proxy
      return 1
    fi
    sleep 0.2
  done
  printf 'Started tinyproxy on 127.0.0.1:%s\n' "$proxy_port"
}

# run_case NAME [VAR=VALUE...]: run export-pmtiles with only these variables
# set. Leaves the exit code in $case_rc; output goes to $case_dir/NAME.*
run_case() {
  local name="$1"
  shift
  case_rc=0
  env -i PATH="/usr/local/bin:/usr/bin:/bin" HOME="${HOME:-/tmp}" "$@" \
    "$root/bin/env-check" export-pmtiles --in "$url" --out "$case_dir/$name" "${region[@]}" \
    > "$case_dir/$name.log" 2>&1 || case_rc=$?
}

expect_success() {
  local name="$1" rows=0
  if [ -f "$case_dir/$name.tsv" ]; then
    rows="$(wc -l < "$case_dir/$name.tsv" | tr -d ' ')"
  fi
  if [ "$case_rc" -eq 0 ] && [ "$rows" -gt 1 ]; then
    passed+=("$label $name")
    printf 'PASS  %s %s: %s rows read\n' "$label" "$name" "$rows"
  else
    report_failure "$label $name" "expected success, got exit $case_rc and $rows rows: $(decisive_lines "$case_dir/$name.log")"
  fi
}

# expect_failure NAME PATTERN...: non-zero exit and every pattern in the output.
expect_failure() {
  local name="$1" pattern
  shift
  if [ "$case_rc" -eq 0 ]; then
    report_failure "$label $name" "expected a failure, but the command succeeded"
    return 0
  fi
  for pattern in "$@"; do
    if ! grep -qiE -- "$pattern" "$case_dir/$name.log"; then
      report_failure "$label $name" "failed as expected, but the message lacks \"$pattern\": $(decisive_lines "$case_dir/$name.log")"
      return 0
    fi
  done
  passed+=("$label $name")
  printf 'PASS  %s %s: failed as expected: %s\n' "$label" "$name" \
    "$(decisive_lines "$case_dir/$name.log" | one_line | cut -c1-300)"
}

system_ca=""
for candidate in "${ca_candidates[@]}"; do
  if [ -f "$candidate" ]; then
    system_ca="$candidate"
    break
  fi
done
ca_copy="$work_dir/unusual-place/my-ca.pem"
empty_ca="$work_dir/unusual-place/empty.pem"
mkdir -p "$work_dir/unusual-place"
: > "$empty_ca"
if [ -n "$system_ca" ]; then
  cp -L "$system_ca" "$ca_copy"
fi

printf 'Machine: %s, glibc %s\n' "$(uname -srm)" \
  "$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || printf unknown)"
printf 'URL: %s\n' "$url"
printf 'System CA bundle: %s\n\n' "${system_ca:-none found}"

if [ "$with_proxy" -eq 1 ]; then
  start_proxy || with_proxy=0
fi

for tarball in "${tarballs[@]}"; do
  label="$(basename "$tarball" .tar.gz)"
  extract_dir="$work_dir/extract/$label"
  case_dir="$work_dir/cases/$label"
  rm -rf "$extract_dir" "$case_dir"
  mkdir -p "$extract_dir" "$case_dir"
  tar -xzf "$tarball" -C "$extract_dir"
  root="$extract_dir/$label"
  printf '===== %s =====\n' "$label"
  if [ ! -x "$root/bin/env-check" ] || [ ! -x "$root/bin/punkst" ]; then
    report_failure "$label" "the tarball has no $label/bin/env-check or $label/bin/punkst"
    continue
  fi

  # env-check refuses to start punkst on a CPU or glibc it was not built for.
  help_rc=0
  env -i PATH="/usr/local/bin:/usr/bin:/bin" "$root/bin/env-check" --help \
    > "$case_dir/env-check.log" 2>&1 || help_rc=$?
  if grep -q 'CPU lacks' "$case_dir/env-check.log"; then
    report_skip "$label: this CPU does not support the tier ($(grep 'CPU lacks' "$case_dir/env-check.log" | head -n 1))"
    continue
  fi
  if [ "$help_rc" -ne 0 ] || ! grep -q 'Available Commands' "$case_dir/env-check.log"; then
    report_failure "$label env-check" "bin/env-check --help exit $help_rc: $(decisive_lines "$case_dir/env-check.log")"
    continue
  fi
  printf 'PASS  %s env-check --help\n' "$label"

  run_case clean
  expect_success clean

  if [ -z "$system_ca" ]; then
    report_skip "$label cert-file: no system CA bundle on this machine to copy"
  elif [ "$hide_system_ca" -eq 1 ]; then
    hide_system_ca_files
    run_case cert-file SSL_CERT_FILE="$ca_copy"
    run_cert_rc="$case_rc"
    run_case no-ca
    no_ca_rc="$case_rc"
    restore_system_ca
    case_rc="$run_cert_rc"
    expect_success cert-file
    case_rc="$no_ca_rc"
    expect_failure no-ca 'certificate'
  else
    run_case cert-file SSL_CERT_FILE="$ca_copy"
    expect_success cert-file
  fi

  run_case empty-cert SSL_CERT_FILE="$empty_ca"
  expect_failure empty-cert 'certificate' 'SSL_CERT_FILE'

  run_case dead-proxy HTTPS_PROXY="http://127.0.0.1:9"
  expect_failure dead-proxy '127\.0\.0\.1'

  if [ "$with_proxy" -eq 1 ]; then
    run_case proxy HTTPS_PROXY="http://127.0.0.1:$proxy_port"
    expect_success proxy
    if grep -qh -- "$host" "$work_dir/tinyproxy.log" "$work_dir/tinyproxy.out" 2>/dev/null; then
      printf '      tinyproxy log: %s\n' \
        "$(grep -h -- "$host" "$work_dir/tinyproxy.log" "$work_dir/tinyproxy.out" 2>/dev/null | tail -n 1 | one_line | cut -c1-200)"
    else
      printf '      note: the tinyproxy log does not mention %s\n' "$host"
    fi
  fi
  printf '\n'
done

printf '===== Summary =====\n'
printf 'passed: %s\n' "${#passed[@]}"
printf 'failed: %s\n' "$failures"
printf 'skipped: %s\n' "${#skipped[@]}"
for item in ${skipped[@]+"${skipped[@]}"}; do
  printf '  skipped: %s\n' "$item"
done
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    printf '### https test on %s\n\n' "$(uname -srm)"
    printf -- '- passed: %s\n- failed: %s\n' "${#passed[@]}" "$failures"
    for item in ${skipped[@]+"${skipped[@]}"}; do
      printf -- '- skipped: %s\n' "$item"
    done
    printf '\n'
  } >> "$GITHUB_STEP_SUMMARY"
fi

[ "$failures" -eq 0 ]
