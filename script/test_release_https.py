"""Smoke-test the executable exactly as a release consumer invokes it."""

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import select
import socket
import socketserver
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
from urllib.parse import urlsplit

S3 = ("s3://cartostore/data/batch=2026_05/xenium-geo-public-dataset-collection/"
      "xenium-human-kidney-igan-bull2024-20260615-sc/genes_all.pmtiles")
BUCKET, KEY = S3[5:].split("/", 1)
HTTPS = f"https://{BUCKET}.s3.amazonaws.com/{KEY}"
REGION = ["--tile-size", "500", "--xmin", "900", "--xmax", "1100",
          "--ymin", "4000", "--ymax", "4200"]


def extract(archive, destination):
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        names = [Path(member.name) for member in members]
        top = archive.name.removesuffix(".tar.gz")
        for member, name in zip(members, names):
            if (name.is_absolute() or ".." in name.parts or not name.parts
                    or name.parts[0] != top or not (member.isfile() or member.isdir())):
                raise ValueError(f"{archive}: incompatible archive entry {member.name}")
        tar.extractall(destination, members)
    return destination / top


class ConnectProxy(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, target, tls):
        self.target = target
        self.tls = tls
        super().__init__(("127.0.0.1", 0), ConnectHandler)

    def handle_error(self, request, address):
        # An untrusted client can close the TLS connection before CONNECT.
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, address)

    def get_request(self):
        client, address = super().get_request()
        client.settimeout(15)
        if self.tls is not None:
            try:
                client = self.tls.wrap_socket(client, server_side=True)
            except OSError:
                client.close()
                raise
        return client, address


class ConnectHandler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline(4096).decode("ascii").split()
        if len(line) != 3 or line[:2] != ["CONNECT", self.server.target]:
            return
        while True:
            header = self.rfile.readline(4096)
            if header in (b"", b"\r\n"):
                break
        host, port = self.server.target.rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=15) as upstream:
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            peers = {self.connection: upstream, upstream: self.connection}
            while True:
                ready = [self.connection] if (
                    isinstance(self.connection, ssl.SSLSocket) and self.connection.pending()
                ) else select.select(list(peers), [], [], 15)[0]
                if not ready:
                    return
                for source in ready:
                    data = source.recv(65536)
                    if not data:
                        return
                    peers[source].sendall(data)


@contextlib.contextmanager
def proxy_url(url, tls=None):
    host = urlsplit(url).hostname
    with ConnectProxy(f"{host}:{urlsplit(url).port or 443}", tls) as proxy:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            scheme = "https" if tls else "http"
            yield f"{scheme}://127.0.0.1:{proxy.server_address[1]}"
        finally:
            proxy.shutdown()
            thread.join()


def make_proxy_cert(work):
    key, cert = work / "key.pem", work / "proxy.pem"
    config = work / "openssl.cnf"
    config.write_text("[req]\ndistinguished_name=dn\nx509_extensions=extensions\n"
                      "[dn]\n[extensions]\nsubjectAltName=IP:127.0.0.1\n"
                      "basicConstraints=critical,CA:TRUE\n")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=punkst local proxy", "-config", str(config),
                    "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    return cert, tls


def smoke(root, work, url, ca, test_proxy):
    binary = root / "bin/punkst"
    env = {"PATH": os.defpath}
    if (root / "bin/env-check").exists():
        probe = subprocess.run([root / "bin/env-check", "--help"], env=env,
                               capture_output=True, text=True, timeout=30)
        if probe.returncode and "CPU lacks" in probe.stderr:
            print(f"SKIP {root.name}: {probe.stderr.strip()}", flush=True)
            return False
        if probe.returncode or "Available Commands" not in (probe.stdout + probe.stderr):
            raise RuntimeError(f"env-check failed: {probe.stdout}\n{probe.stderr}")
    probe = subprocess.run([binary, "--help"], env=env, capture_output=True, text=True, timeout=30)
    if probe.returncode or "Available Commands" not in (probe.stdout + probe.stderr):
        raise RuntimeError(f"bin/punkst --help failed: {probe.stdout}\n{probe.stderr}")

    def run(label, src=url, error=None, **settings):
        out = work / label
        result = subprocess.run([binary, "export-pmtiles", "--in", src, "--out", out, *REGION],
                                env=env | settings, capture_output=True, text=True, timeout=120)
        if error is None:
            if result.returncode or not out.with_suffix(".tsv").exists():
                raise RuntimeError(f"{label}: {result.stdout}\n{result.stderr}")
            rows = out.with_suffix(".tsv").read_bytes()
            if rows.count(b"\n") < 2:
                raise RuntimeError(f"{label}: expected a nonempty region")
        elif result.returncode == 0 or error not in (result.stdout + result.stderr).lower():
            raise RuntimeError(f"{label}: expected {error}: {result.stdout}\n{result.stderr}")
        print(f"PASS {root.name} {label}", flush=True)
        return rows if error is None else None

    direct = run("direct")
    if url == HTTPS and run("s3", src=S3) != direct:
        raise RuntimeError("S3 and HTTPS produced different output")
    if run("explicit-ca", SSL_CERT_FILE=str(ca)) != direct:
        raise RuntimeError("explicit CA changed the output")
    empty = work / "empty.pem"
    empty.touch()
    run("empty-ca", error="certificate", SSL_CERT_FILE=str(empty))

    if test_proxy:
        with proxy_url(url) as address:
            if run("http-proxy", HTTPS_PROXY=address) != direct:
                raise RuntimeError("plain HTTP proxy changed the output")
        cert, tls = make_proxy_cert(work)
        combined = work / "combined.pem"
        combined.write_bytes(ca.read_bytes() + b"\n" + cert.read_bytes())
        with proxy_url(url, tls) as address:
            run("untrusted-tls-proxy", error="certificate", HTTPS_PROXY=address,
                SSL_CERT_FILE=str(ca))
            if run("trusted-tls-proxy", HTTPS_PROXY=address, SSL_CERT_FILE=str(combined)) != direct:
                raise RuntimeError("TLS proxy changed the output")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tarballs", nargs="+", type=Path)
    parser.add_argument("--url", default=HTTPS)
    parser.add_argument("--ca-file", type=Path, default=ssl.get_default_verify_paths().cafile)
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--allow-unsupported-cpu", action="store_true")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if args.ca_file is None or not args.ca_file.is_file():
        parser.error("a readable system CA bundle is required (use --ca-file)")
    if args.results_dir:
        args.results_dir.mkdir(parents=True, exist_ok=True)
    for tarball in args.tarballs:
        with tempfile.TemporaryDirectory(dir=args.work_dir) as directory:
            work = Path(directory)
            root = extract(tarball, work)
            if smoke(root, work, args.url, args.ca_file, args.proxy):
                if args.results_dir:
                    with tarball.open("rb") as artifact:
                        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
                    (args.results_dir / (tarball.name + ".passed")).write_text(digest + "\n")
            elif not args.allow_unsupported_cpu:
                raise SystemExit("this tarball requires a runner with a different CPU")


if __name__ == "__main__":
    main()
