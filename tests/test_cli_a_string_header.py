from io import StringIO

from rulest.cli import _write_a_string_output_header


def test_final_header_has_no_a_string_claim_when_output_has_no_a_rules():
    stream = StringIO()

    _write_a_string_output_header(stream, 0)

    assert stream.getvalue() == ''


def test_final_header_describes_real_a_string_export_and_implementation():
    stream = StringIO()

    _write_a_string_output_header(stream, 3)

    header = stream.getvalue()
    assert '# A-string rules  : 3 exported' in header
    assert 'Hashcat 8.1.0+ AN"STR" syntax' in header
    assert 'RULEOPS CPU reference and OpenCL apply()' in header
    assert 'UTF-8-byte based; positions 0-35, or z to append' in header
