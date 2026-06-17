"""Summarise, organise, generate-doc and document QA workflows."""

from akma.workflows import (
    ContentOrganizer, DocumentGenerator, Summarizer, check_document,
)


def test_summarize_bullets():
    text = ("First sentence about the system. Second sentence with more detail. "
            "Third sentence concluding the topic.")
    out = Summarizer().summarize(text, style="a 2-bullet TL;DR")
    assert out.count("-") >= 2


def test_organize_classifies_and_tags():
    org = ContentOrganizer()
    result = org.organize_document(
        "Runbook", "This runbook describes the procedure and steps to restart.")
    assert "category" in result and "tags" in result
    assert len(result["tags"]) >= 1


def test_build_index_groups_by_category():
    organized = [
        {"title": "A", "category": "Process", "tags": ["x"], "one_line_summary": "s"},
        {"title": "B", "category": "Reference", "tags": ["y"], "one_line_summary": "s"},
    ]
    md = ContentOrganizer.build_index(organized)
    assert "## Process" in md and "## Reference" in md


def test_generate_doc_has_all_sections():
    dg = DocumentGenerator()
    doc = dg.generate("runbook", "restart service\ncheck health")
    for section in ["Purpose", "Procedure", "Rollback", "Escalation Contacts"]:
        assert section in doc


def test_generate_doc_unknown_template():
    import pytest
    with pytest.raises(KeyError):
        DocumentGenerator().generate("nope", "notes")


def test_check_document_flags_issues():
    bad = "Some text with a TODO and no title."
    result = check_document(bad, required_sections=["Setup"])
    assert not result["passed"]
    assert any("title" in i.lower() for i in result["issues"])
    assert any("Setup" in i for i in result["issues"])


def test_check_document_passes_good_doc():
    good = ("# Title\n\nA summary paragraph explaining the document.\n\n"
            "## Setup\n\nInstall the dependencies and configure the service.")
    result = check_document(good, required_sections=["Setup"])
    assert result["passed"]
