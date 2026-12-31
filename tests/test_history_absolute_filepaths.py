from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_saved_run_manifests_do_not_persist_absolute_input_paths():
    source = (ROOT / "programs" / "app.py").read_text(encoding="utf-8")
    assert 'record["filepath"] = os.path.abspath(raw_path)' not in source
    assert '"filepath": str(path.resolve())' not in source
    assert 'normalized["filepath"] = filepath' not in source
    assert 'normalized_item["filepath"] = filepath' not in source
    assert "_rewrite_saved_manifest_without_input_filepaths" in source


def test_saved_run_artifacts_do_not_expose_absolute_paths():
    source = (ROOT / "programs" / "app.py").read_text(encoding="utf-8")
    assert '"absolute_path": os.path.abspath(str(directory / Path(path.as_posix())))' not in source
    assert '"path": path.as_posix()' in source  # Relative paths remain for preview/download routing.


def test_run_storage_ui_hides_input_and_artifact_filepaths():
    source = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "Input filepath:" not in source
    assert "Filepath: ${absolutePath}" not in source
    assert "file.absolute_path" not in source
    assert "copy.append(open, meta);" in source
    assert "copy.append(name, size);" in source


def test_run_storage_and_chart_layout_cache_keys_were_bumped():
    source = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "storage-no-paths=20261231b" in source
    assert "chart-intrinsic-sizing=20261231b" in source


def test_legacy_saved_manifest_paths_are_removed_on_read(tmp_path):
    import ast
    import json
    import os
    import stat

    source_path = ROOT / "programs" / "app.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_rewrite_saved_manifest_without_input_filepaths"
    )
    namespace = {"Path": Path, "os": os, "stat_module": stat, "json": json}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)

    manifest_path = tmp_path / ".ruleops-history.json"
    legacy = {
        "schema_version": 1,
        "inputs": [{"slot": 1, "name": "rules.rule", "filepath": "/private/home/rules.rule"}],
    }
    manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
    namespace["_rewrite_saved_manifest_without_input_filepaths"](manifest_path, legacy)

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["inputs"] == [{"slot": 1, "name": "rules.rule"}]


def test_aether_gallery_uses_intrinsic_chart_dimensions_and_keeps_captions():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")
    assert "img.naturalWidth / img.naturalHeight" in js
    assert "description: kind ? kind.description" in js
    assert "aether-chart-thumb--wide" in js
    assert "aspect-ratio:16/9" not in css
    assert "aspect-ratio:1/1" not in css
    assert "width:100%" in css and "height:auto" in css
