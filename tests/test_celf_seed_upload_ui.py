from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_rule_selection_exposes_separate_celf_seed_upload_and_saved_rules_picker():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert '<label class="secondary-upload" for="celf_seed-file">＋ Upload CELF rules file<input id="celf_seed-file"' in html
    assert 'id="celf-library-seed" data-library-field="celf_seed"' in html
    assert 'id="celf_seed-state"' in html
    assert 'aria-label="CELF custom seed rules source"' in html


def test_stage_s_and_celf_seed_uploads_and_library_state_are_independent():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert html.count('id="seed-file"') == 1
    assert html.count('id="celf_seed-file"') == 1
    assert html.count('data-library-field="seed"') == 1
    assert html.count('data-library-field="celf_seed"') == 1
    assert "document.querySelectorAll('[data-library-field]')" in js
    assert "select.addEventListener('change', () => selectLibraryAsset(select.dataset.libraryField, select.value, select))" in js
    assert "function setSeedFileStatus(message" in js
    assert "function setCelfSeedFileStatus(message" in js
    assert "setSeedFileStatus(`✓ ${result.name} · ${humanSize(result.size)}`)" in js
    assert "setCelfSeedFileStatus(`✓ ${result.name} · ${humanSize(result.size)}`)" in js
    assert "setSeedFileStatus(`✓ ${result.name} · ${humanSize(result.size)} · saved`)" in js
    assert "setCelfSeedFileStatus(`✓ ${result.name} · ${humanSize(result.size)} · saved`)" in js
    assert "celf_seed_file_size_bytes" in js
    assert "!uploadState.celf_seed" in js
