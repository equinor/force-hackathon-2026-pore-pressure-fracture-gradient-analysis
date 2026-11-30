import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ppfg_agent.ollama import _validate_findings, extract_page
from ppfg_agent.report import ReportPage, load_report
from ppfg_agent.search import candidate_pages, find_categories


class ReportLoadingTests(unittest.TestCase):
    def test_loads_wrapped_diskos_report_and_page_quality(self) -> None:
        data = {
            "report.pdf": {
                "original_document_metadata": {
                    "title": "Final report",
                    "wellName": "30/7-1",
                },
                "pages": [
                    {
                        "page_no": 3,
                        "page_metadata": {
                            "quality": "Reliable",
                            "image_quality_score": 3.5,
                        },
                        "OCR": {"ocr_markdown": "Casing shoe at 340 m."},
                        "AI": {"page_summary": "Casing was set."},
                    }
                ],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            report = load_report(path)

        self.assertEqual(report.well_name, "30/7-1")
        self.assertEqual(report.pages[0].page_no, 3)
        self.assertEqual(report.pages[0].quality, "Reliable")
        self.assertEqual(report.pages[0].image_quality_score, 3.5)

    def test_rejects_ambiguous_report_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"a": {}, "b": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one report"):
                load_report(path)


class CandidateSearchTests(unittest.TestCase):
    def test_does_not_classify_operational_pressure_as_formation_test(self) -> None:
        self.assertEqual(find_categories("Test choke and kill lines to 2000 psi."), ())

    def test_does_not_treat_navigation_fit_as_formation_test(self) -> None:
        self.assertEqual(find_categories("The best fit was plotted on a chart."), ())

    def test_finds_abbreviated_leak_off_test(self) -> None:
        self.assertEqual(
            find_categories("LOT 500 psi at casing shoe."),
            ("casing_shoe", "formation_test"),
        )

    def test_finds_casing_shoe_and_loss_events(self) -> None:
        categories = find_categories(
            "Land casing with casing shoe at 340 m. Loss of circulation occurred."
        )
        self.assertEqual(categories, ("casing_shoe", "drilling_event"))

    def test_inspect_reports_page_candidates(self) -> None:
        page = ReportPage(
            page_no=7,
            text="Mud weight was 10 ppg.",
            summary="",
            quality="Reliable",
            image_quality_score=None,
        )
        self.assertEqual(candidate_pages((page,))[0][1], ("mud_weight",))


class EvidenceValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = ReportPage(
            page_no=12,
            text="The casing shoe was set at 340 m RKB.",
            summary="",
            quality="Reliable",
            image_quality_score=3.0,
        )

    def test_accepts_exact_evidence_and_attaches_provenance(self) -> None:
        result = _validate_findings(
            {
                "findings": [
                    {
                        "category": "casing_shoe",
                        "item": "casing shoe depth",
                        "value": "340",
                        "unit": "m",
                        "depth": "340",
                        "depth_from": None,
                        "depth_to": None,
                        "depth_unit": "m",
                        "datum": "RKB",
                        "test_type": None,
                        "evidence": "casing shoe was set at 340 m RKB",
                    }
                ]
            },
            self.page,
            ("casing_shoe",),
        )
        self.assertEqual(result[0]["page_no"], 12)
        self.assertEqual(result[0]["review_status"], "needs_review")

    def test_rejects_evidence_not_in_source_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match OCR text"):
            _validate_findings(
                {
                    "findings": [
                        {
                            "category": "casing_shoe",
                            "evidence": "casing shoe at 500 m",
                        }
                    ]
                },
                self.page,
                ("casing_shoe",),
            )

    def test_rejects_value_not_supported_by_evidence(self) -> None:
        with self.assertRaisesRegex(ValueError, "not supported by the evidence"):
            _validate_findings(
                {
                    "findings": [
                        {
                            "category": "casing_shoe",
                            "value": "500",
                            "evidence": "casing shoe was set at 340 m RKB",
                        }
                    ]
                },
                self.page,
                ("casing_shoe",),
            )


class LocalModelTests(unittest.TestCase):
    def test_extract_page_uses_loopback_ollama_and_parses_findings(self) -> None:
        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def read(self) -> bytes:
                content = json.dumps({"findings": []})
                return json.dumps(
                    {"message": {"content": content}}
                ).encode("utf-8")

        page = ReportPage(
            page_no=1,
            text="A formation test was conducted.",
            summary="",
            quality=None,
            image_quality_score=None,
        )
        with patch("ppfg_agent.ollama.urlopen", return_value=FakeResponse()) as mock:
            result = extract_page(page, ("formation_test",), "local-model")

        self.assertEqual(result, [])
        self.assertEqual(
            mock.call_args.args[0].full_url,
            "http://127.0.0.1:11434/api/chat",
        )


if __name__ == "__main__":
    unittest.main()
