#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  script/build_static_curl.sh --prefix DIR [options]

Build a static OpenSSL and a minimal static libcurl (http and https only) from
pinned, checksum-verified release tarballs and install them into DIR. Pass DIR
to CMake as -DPUNKST_STATIC_CURL_PREFIX=DIR, or to
script/package_linux_release.sh as --static-curl-prefix DIR.

The resulting libcurl needs no run-time TLS plug-ins and no extra shared
libraries. It has no built-in certificate path: punkst picks the certificate
bundle at run time (see "Reading over https" in docs/install.md).

Required:
  --prefix DIR            Install prefix (created if missing)

Options:
  --work-dir DIR          Download and build directory, default: DIR/build
  --jobs N                Parallel build jobs, default: 4
  --force                 Rebuild even if DIR already holds these versions
  --help                  Show this help

Needs: a C compiler, make, perl (with its core modules), tar, and curl or wget.
EOF
}

# Pinned releases. To update: change the version and the SHA-256 of the
# .tar.gz published by the project (OpenSSL: the .sha256 file next to the
# tarball on GitHub; curl: https://curl.se/download.html).
openssl_version="3.5.9"
openssl_sha256="603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a"
openssl_url="https://github.com/openssl/openssl/releases/download/openssl-$openssl_version/openssl-$openssl_version.tar.gz"
curl_version="8.23.0"
curl_sha256="e3de77cfa6367083c776a26647fc9f633b538c06c3baa73d931a252ac8f72b49"
curl_url="https://curl.se/download/curl-$curl_version.tar.gz"

prefix=""
work_dir=""
jobs=4
force=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --prefix)
      prefix="${2:-}"; shift 2 ;;
    --work-dir)
      work_dir="${2:-}"; shift 2 ;;
    --jobs)
      jobs="${2:-}"; shift 2 ;;
    --force)
      force=1; shift ;;
    --help)
      usage; exit 0 ;;
    *)
      printf 'Unknown argument: %s\n\n' "$1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [ -z "$prefix" ]; then
  usage >&2
  exit 2
fi

mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd)"
if [ -z "$work_dir" ]; then
  work_dir="$prefix/build"
fi
mkdir -p "$work_dir"
work_dir="$(cd "$work_dir" && pwd)"

stamp="$prefix/VERSIONS.txt"
stamp_text="curl=$curl_version
openssl=$openssl_version"
if [ "$force" -ne 1 ] && [ -f "$stamp" ] && [ -f "$prefix/lib/libcurl.a" ] &&
   [ "$(cat "$stamp")" = "$stamp_text" ]; then
  printf 'Static curl %s + OpenSSL %s already present in %s\n' \
    "$curl_version" "$openssl_version" "$prefix"
  exit 0
fi
rm -f "$stamp"

for tool in make perl tar; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'ERROR: %s is needed to build static curl but was not found.\n' "$tool" >&2
    exit 1
  fi
done

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

# fetch URL SHA256: download into $work_dir unless a verified copy is there.
fetch() {
  local url="$1" expected="$2" file actual
  file="$work_dir/$(basename "$url")"
  if [ ! -f "$file" ] || [ "$(sha256_of "$file")" != "$expected" ]; then
    rm -f "$file"
    printf 'Downloading %s\n' "$url"
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL --retry 3 --retry-delay 5 -o "$file" "$url"
    elif command -v wget >/dev/null 2>&1; then
      wget -q -O "$file" "$url"
    else
      printf 'ERROR: neither curl nor wget is available to download %s\n' "$url" >&2
      exit 1
    fi
  fi
  actual="$(sha256_of "$file")"
  if [ "$actual" != "$expected" ]; then
    printf 'ERROR: checksum mismatch for %s\n  expected %s\n  actual   %s\n' \
      "$file" "$expected" "$actual" >&2
    exit 1
  fi
  printf 'Verified %s\n' "$(basename "$file")"
}

fetch "$openssl_url" "$openssl_sha256"
fetch "$curl_url" "$curl_sha256"

openssl_src="$work_dir/openssl-$openssl_version"
curl_src="$work_dir/curl-$curl_version"
rm -rf "$openssl_src" "$curl_src"
tar -xzf "$work_dir/openssl-$openssl_version.tar.gz" -C "$work_dir"
tar -xzf "$work_dir/curl-$curl_version.tar.gz" -C "$work_dir"

# OpenSSL: static libraries only, everything compiled in (no loadable
# providers or engines, no configuration file read at start-up). --openssldir
# points inside the prefix so that no host file is ever picked up by accident.
printf '\n===== Building OpenSSL %s =====\n' "$openssl_version"
(
  cd "$openssl_src"
  ./Configure \
    --prefix="$prefix" \
    --libdir=lib \
    --openssldir="$prefix/ssl" \
    no-shared no-module no-engine no-dso no-legacy no-comp \
    no-apps no-docs no-tests no-autoload-config \
    -fPIC
  make -j "$jobs"
  make install_sw
)

# curl: http and https only, OpenSSL as the only TLS library, no optional
# dependencies. Proxy support stays on (HTTPS_PROXY / NO_PROXY are read by
# libcurl itself). No built-in CA bundle or path: punkst chooses it at run time.
# LIBS covers what a static libcrypto needs on older glibc; both libraries
# also exist on macOS.
printf '\n===== Building curl %s =====\n' "$curl_version"
(
  cd "$curl_src"
  CPPFLAGS="-I$prefix/include ${CPPFLAGS:-}" \
  PKG_CONFIG_PATH="$prefix/lib/pkgconfig" LIBS="-lpthread -ldl" ./configure \
    --prefix="$prefix" \
    --libdir="$prefix/lib" \
    --disable-shared --enable-static --with-pic \
    --disable-dependency-tracking \
    --with-openssl="$prefix" \
    --without-ca-bundle --without-ca-path --without-ca-fallback \
    --disable-openssl-auto-load-config \
    --enable-http --enable-proxy \
    --disable-ftp --disable-file --disable-ipfs --disable-ldap --disable-ldaps \
    --disable-rtsp --disable-dict --disable-telnet --disable-tftp --disable-pop3 \
    --disable-imap --disable-smtp --disable-gopher --disable-mqtt \
    --disable-websockets --disable-ntlm --disable-kerberos-auth \
    --disable-negotiate-auth --disable-ech --disable-httpsrr --disable-ares \
    --disable-manual --disable-docs --disable-libcurl-option \
    --without-zlib --without-brotli --without-zstd --without-libpsl \
    --without-libgsasl --without-libssh2 --without-libssh --without-libidn2 \
    --without-apple-idn --without-nghttp2 --without-ngtcp2 --without-nghttp3 \
    --without-quiche --without-libuv --without-gssapi --without-ldap \
    --without-zsh-functions-dir --without-fish-functions-dir
  make_flags=()
  if [ "$(uname -s)" = Darwin ]; then
    # curl configure converts -I to -isystem. On Intel macOS this can let
    # Homebrew's /usr/local/include override the matching OpenSSL headers.
    make_flags+=("CPPFLAGS=-I$prefix/include ${CPPFLAGS:-}")
  fi
  make -j "$jobs" ${make_flags[@]+"${make_flags[@]}"}
  make ${make_flags[@]+"${make_flags[@]}"} install
)

mkdir -p "$prefix/share/licenses"
cp "$openssl_src/LICENSE.txt" "$prefix/share/licenses/LICENSE.openssl"
cp "$curl_src/COPYING" "$prefix/share/licenses/LICENSE.curl"

# Self-check: the curl tool built next to the library is linked against the
# same static libcurl, so its version line tells what the library contains.
for file in include/curl/curl.h lib/libcurl.a lib/libssl.a lib/libcrypto.a bin/curl; do
  if [ ! -f "$prefix/$file" ]; then
    printf 'ERROR: expected %s after the build, but it is missing.\n' "$prefix/$file" >&2
    exit 1
  fi
done
version_text="$("$prefix/bin/curl" --version)"
printf '\n%s\n' "$version_text"
case "$version_text" in
  *"OpenSSL/$openssl_version"*) ;;
  *)
    printf 'ERROR: the static curl does not report OpenSSL/%s.\n' "$openssl_version" >&2
    exit 1 ;;
esac
if ! printf '%s\n' "$version_text" | grep -q '^Protocols:.* https'; then
  printf 'ERROR: the static curl was built without https.\n' >&2
  exit 1
fi

printf '%s\n' "$stamp_text" > "$stamp"
printf '\nInstalled static curl %s + OpenSSL %s into %s\n' \
  "$curl_version" "$openssl_version" "$prefix"
