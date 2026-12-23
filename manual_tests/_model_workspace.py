"""Build an isolated model and variant tree for GPU integration tests."""

from pathlib import Path
import re
import shutil

from check_hard_coded_values import main as check_constants


ROOT = Path(__file__).resolve().parents[1]


def prepare_workspace(output):
    """Copy only model sources to an isolated checkout for GPU checks."""
    output = Path(output).resolve()
    workspace = output / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    files = [p for p in ROOT.iterdir() if p.is_file() and p.suffix in (".py", ".cpp", ".h", ".cuh")]
    files.append(ROOT / "tools/remove_anchors_from_cell_vtks.py")
    for directory in ("variants", "optimizer"):
        files.extend(p for p in (ROOT / directory).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".cpp", ".h", ".cuh")
                     and "__pycache__" not in p.parts)
    for source in files:
        target = workspace / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    # Build the small domain before initialization so the grid dimensions and
    # compiled array sizes follow the same bounds.
    model_path = workspace / "model.py"
    source, count = re.subn(r"^BOUNDARY_COORDS = .*?$", "BOUNDARY_COORDS = [50., -50., 50., -50., 50., -50.]",
                            model_path.read_text(encoding="utf-8"), count=1, flags=re.M)
    assert count == 1
    model_path.write_text(source, encoding="utf-8")
    # The radial glia variant declares its own bounds in PARAMS.
    rg_path = workspace / "variants/radial_glia/__init__.py"
    source, count = re.subn(r'("BOUNDARY_COORDS"\s*:\s*)\[[^\]]+\]',
                            r'\g<1>[50., -50., 50., -50., 50., -50.]',
                            rg_path.read_text(encoding="utf-8"), count=1)
    assert count == 1
    rg_path.write_text(source, encoding="utf-8")
    # Synchronize RTC constants only in the isolated copy.
    roots = [workspace, *(workspace / "variants").iterdir()]
    args = ["--model-file", str(workspace / "model.py"), "--no-recursive", "--fix"]
    for root in roots:
        if root.is_dir() or root.suffix == ".py":
            args.extend(["--scan-root", str(root)])
    if check_constants(args):
        raise RuntimeError("Could not synchronize constants in the isolated validation workspace")
    return workspace
