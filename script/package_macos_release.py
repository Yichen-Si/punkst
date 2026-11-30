"""Assemble a relocatable macOS release from an already built executable."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def is_system(name):
    return name.startswith(("/usr/lib/", "/System/Library/"))


def dependencies(binary, dylib):
    lines = command("otool", "-L", binary).splitlines()[1:]
    return [line.strip().split(" (compatibility version", 1)[0]
            for line in lines[int(dylib):]]


def remove_rpaths(binary):
    load_commands = command("otool", "-l", binary)
    for path in re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.*?) \(offset", load_commands):
        subprocess.run(["install_name_tool", "-delete_rpath", path, binary], check=True)


def package(args):
    label = f"punkst-{args.version}-macos-{args.arch}"
    args.dist.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dist) as scratch:
        root = Path(scratch) / label
        (root / "bin").mkdir(parents=True)
        (root / "lib").mkdir()
        (root / "licenses").mkdir()
        for file in ("LICENSE", "README.md"):
            shutil.copy2(file, root)
        shutil.copytree("docs", root / "docs", symlinks=False)
        for file in (args.static_curl / "share/licenses").iterdir():
            shutil.copy2(file, root / "licenses")
        prefixes = [Path(command("brew", "--prefix", formula)).resolve()
                    for formula in ("tbb", "libpng", "xz")]
        seen = {}
        licensed = set()

        def stage(source, dest, dylib=False):
            shutil.copyfile(source, dest)
            dest.chmod(0o755)
            if command("lipo", "-archs", dest) != args.arch:
                raise ValueError(f"{source}: expected architecture {args.arch}")
            targets = re.findall(r"\bminos (\d+(?:\.\d+)+)", command("vtool", "-show-build", dest))
            if not targets or any(tuple(map(int, version.split("."))) > (15, 0, 0)
                                  for version in targets):
                raise ValueError(f"{source}: missing or incompatible macOS deployment target")
            remove_rpaths(dest)
            if dylib:
                subprocess.run(["install_name_tool", "-id", f"@loader_path/{dest.name}", dest],
                               check=True)
            for old in dependencies(source, dylib):
                if is_system(old):
                    continue
                name = Path(old).name
                candidates = ([Path(old)] if old.startswith("/") else
                              [prefix / "lib" / name for prefix in prefixes])
                paths = {path.resolve() for path in candidates if path.is_file()}
                if len(paths) != 1:
                    raise ValueError(f"{source}: cannot resolve {old} uniquely")
                lib = paths.pop()
                owner = next((prefix for prefix in prefixes if lib.is_relative_to(prefix)), None)
                if owner is None:
                    raise ValueError(f"{source}: unexpected runtime dependency {lib}")
                if name in seen and seen[name] != lib:
                    raise ValueError(f"conflicting libraries named {name}")
                if name not in seen:
                    seen[name] = lib
                    stage(lib, root / "lib" / name, dylib=True)
                if owner not in licensed:
                    files = sorted(path for path in owner.iterdir() if path.is_file() and
                                   path.name.upper().startswith(("LICENSE", "COPYING", "COPYRIGHT",
                                                                  "NOTICE")))
                    if not files:
                        raise ValueError(f"no license found under {owner}")
                    for file in files:
                        shutil.copy2(file, root / "licenses" / f"{owner.parent.name}-{file.name}")
                    licensed.add(owner)
                target = f"@loader_path/{name}" if dylib else f"@loader_path/../lib/{name}"
                if target != old:
                    subprocess.run(["install_name_tool", "-change", old, target, dest], check=True)

        stage(args.binary, root / "bin/punkst")
        for binary in [*sorted((root / "lib").iterdir()), root / "bin/punkst"]:
            subprocess.run(["codesign", "--force", "--sign", "-", binary], check=True)
            subprocess.run(["codesign", "--verify", "--strict", binary], check=True)
        (root / "BUILDINFO.txt").write_text(
            f"version={args.version}\nos=macos\narch={args.arch}\nmacos_min=15.0\n"
            f"remote_io=static {(args.static_curl / 'VERSIONS.txt').read_text().strip().replace(chr(10), ' ')}\n"
        )
        archive = Path(scratch) / (label + ".tar.gz")
        with tarfile.open(archive, "w:gz", dereference=True) as tar:
            tar.add(root, arcname=label)
        archive.replace(args.dist / archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--arch", choices=["arm64", "x86_64"], required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--static-curl", type=Path, required=True)
    parser.add_argument("--dist", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]*", args.version):
        parser.error("invalid version")
    package(args)


if __name__ == "__main__":
    main()
