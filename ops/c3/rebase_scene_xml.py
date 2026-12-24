"""Rebase the frozen C1 scene without changing the source or reference assets."""
import argparse
from pathlib import Path, PureWindowsPath
import xml.etree.ElementTree as ET


REFERENCE = PureWindowsPath(r"D:\HRI benchmark\runtime_b\reference")


def rebase(source, ref_root, output):
    root = ref_root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    tree = ET.parse(source)
    for element in tree.iter():
        if element.tag not in ("mesh", "texture") or "file" not in element.attrib:
            continue
        original = PureWindowsPath(element.attrib["file"])
        relative = original.relative_to(REFERENCE)
        if ".." in relative.parts:
            raise ValueError(f"Unsafe asset path: {original}")
        path = root.joinpath(*relative.parts).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid {element.tag} asset: {path}")
        element.set("file", path.as_posix())
    # Validate every dependency before creating anything, including partial output.
    with output.open("xb") as stream:
        tree.write(stream, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--ref-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rebase(args.source, args.ref_root, args.output)
