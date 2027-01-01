"""
test_app.py — OncoTriage AI

Unit tests for variant parsing, scoring helpers, and data utilities.
Run: python -m pytest test_app.py -v
"""

import sys
import os
import warnings
import numpy as np
import pytest
from sklearn.exceptions import InconsistentVersionWarning

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from utils import (
    parse_variant,
    validate_dna_sequence,
    apply_variant_to_sequence,
    VariantCoordinateError,
    annotate_variant,
    compute_sequence_log_likelihood,
    compute_likelihood_delta,
    _risk_color,
    risk_label,
    results_to_csv,
)
from model import (
    _decode_npz,
    _compute_ll,
    _extract_ll_from_generate,
    _heuristic_risk,
    _sanitize_response_snippet,
    InferenceUnavailableError,
    BRCAScorer,
    ML_MODEL_PATH,
    build_synthetic_training_data,
)
from clinvar_data import (
    get_demo_sequence,
    parse_clinvar_records,
)


# ── Variant parsing ────────────────────────────────────────────────────────────

class TestParseVariant:
    def test_cdna_hgvs(self):
        v = parse_variant("c.5123C>A")
        assert v is not None
        assert v["type"] == "cdna"
        assert v["ref"] == "C"
        assert v["alt"] == "A"

    def test_cdna_hgvs_lowercase(self):
        v = parse_variant("c.185g>a")
        assert v is not None
        assert v["ref"] == "G"
        assert v["alt"] == "A"

    def test_genomic_hgvs(self):
        v = parse_variant("g.41246481C>T")
        assert v is not None
        assert v["type"] == "genomic"
        assert v["position"] == 41246481

    def test_positional_space(self):
        v = parse_variant("185 A>G")
        assert v is not None
        assert v["position"] == 185
        assert v["ref"] == "A"
        assert v["alt"] == "G"

    def test_invalid_variant(self):
        assert parse_variant("not_a_variant") is None
        assert parse_variant("") is None
        assert parse_variant("c.ABCX>Y") is None

    def test_intronic_position(self):
        v = parse_variant("c.5946+1G>T")
        assert v is not None  # should match the base pattern

    def test_synonymous_detected(self):
        v = parse_variant("c.100A>A")
        # ref == alt is valid to parse but app flags separately
        assert v is not None
        assert v["ref"] == v["alt"]


# ── Sequence validation ────────────────────────────────────────────────────────

class TestValidateDNASequence:
    def test_valid(self):
        ok, msg = validate_dna_sequence("ATCGATCGATCG")
        assert ok, msg

    def test_too_short(self):
        ok, msg = validate_dna_sequence("ATCG")
        assert not ok
        assert "short" in msg.lower()

    def test_invalid_chars(self):
        ok, msg = validate_dna_sequence("ATCGNNNNXXXX")
        assert not ok
        assert "invalid" in msg.lower()

    def test_lowercase_normalised(self):
        ok, msg = validate_dna_sequence("atcgatcgatcg")
        assert ok

    def test_empty(self):
        ok, msg = validate_dna_sequence("")
        assert not ok


# ── Sequence mutation ──────────────────────────────────────────────────────────

class TestApplyVariant:
    SEQ = "ATCGATCGATCGATCGATCGATCG"

    def test_simple_snv(self):
        parsed = {"type": "positional", "position": 5, "ref": "A", "alt": "T"}
        ref_ctx, alt_ctx = apply_variant_to_sequence(self.SEQ, parsed, 20)
        assert len(ref_ctx) <= 20
        assert len(alt_ctx) <= 20
        assert ref_ctx != alt_ctx or parsed["ref"] == parsed["alt"]

    def test_context_clipped(self):
        parsed = {"type": "positional", "position": 1, "ref": "A", "alt": "G"}
        ref_ctx, alt_ctx = apply_variant_to_sequence(self.SEQ, parsed, 512)
        # Cannot exceed original sequence length
        assert len(ref_ctx) <= len(self.SEQ)

    def test_cdna_variant(self):
        parsed = parse_variant("c.5A>T")
        ref_ctx, alt_ctx = apply_variant_to_sequence(self.SEQ, parsed, 20)
        assert isinstance(ref_ctx, str)
        assert isinstance(alt_ctx, str)

    def test_alt_base_lands_on_the_requested_position(self):
        parsed = {"type": "positional", "position": 5, "ref": "A", "alt": "T"}
        ref_ctx, alt_ctx = apply_variant_to_sequence(self.SEQ, parsed, 512)
        diffs = [i for i, (a, b) in enumerate(zip(ref_ctx, alt_ctx)) if a != b]
        assert diffs == [4], f"expected a single change at 0-based index 4, got {diffs}"
        assert ref_ctx[4] == "A" and alt_ctx[4] == "T"

    def test_position_past_end_of_sequence_is_rejected(self):
        # c.185G>A against a 24 bp sequence used to clamp to the LAST base and
        # score a different variant silently.
        parsed = parse_variant("c.185G>A")
        with pytest.raises(VariantCoordinateError):
            apply_variant_to_sequence(self.SEQ, parsed, 512)

    def test_ref_allele_mismatch_is_rejected(self):
        parsed = {"type": "positional", "position": 5, "ref": "C", "alt": "T"}
        with pytest.raises(VariantCoordinateError):
            apply_variant_to_sequence(self.SEQ, parsed, 512)

    def test_unresolvable_offset_position_is_rejected(self):
        # 5'UTR coordinates such as c.-21G>T used to fall back to position 1.
        parsed = parse_variant("c.-21G>T")
        with pytest.raises(VariantCoordinateError):
            apply_variant_to_sequence(self.SEQ, parsed, 512)


# ── Annotation ─────────────────────────────────────────────────────────────────

class TestAnnotateVariant:
    def test_transition(self):
        parsed = {"ref": "A", "alt": "G", "position": "100"}
        ann = annotate_variant(parsed)
        assert "Transition" in ann

    def test_transversion(self):
        parsed = {"ref": "A", "alt": "C", "position": "100"}
        ann = annotate_variant(parsed)
        assert "Transversion" in ann

    def test_splice_site(self):
        parsed = {"ref": "G", "alt": "A", "position": "c.1234+1"}
        ann = annotate_variant(parsed)
        assert "splice" in ann.lower()

    def test_intronic_near(self):
        parsed = {"ref": "T", "alt": "A", "position": "c.500+5"}
        ann = annotate_variant(parsed)
        assert "intronic" in ann.lower() or "Intronic" in ann or "Transition" in ann


# ── Log-likelihood computation ─────────────────────────────────────────────────

class TestLogLikelihood:
    def _make_logits(self, seq_len: int, favor_base: str = "A") -> np.ndarray:
        """Make dummy logits that strongly favor one base."""
        logits = np.zeros((seq_len, 512), dtype=np.float32)
        base_idx = ord(favor_base)
        logits[:, base_idx] = 10.0  # strong signal
        return logits

    def test_high_ll_for_correct_base(self):
        logits = self._make_logits(5, "A")
        seq = "AAAAA"
        ll = compute_sequence_log_likelihood(logits, seq)
        assert ll > -0.05, f"Expected near-0 LL for confident prediction, got {ll}"

    def test_low_ll_for_wrong_base(self):
        logits = self._make_logits(5, "A")
        seq = "CCCCC"
        ll = compute_sequence_log_likelihood(logits, seq)
        assert ll < -3.0, f"Expected low LL for mis-predicted sequence, got {ll}"

    def test_delta_negative_for_damaging(self):
        logits_ref = self._make_logits(5, "A")
        logits_alt = self._make_logits(5, "C")  # alt doesn't match ref
        delta = compute_likelihood_delta(logits_ref, "AAAAA", logits_alt, "CAAAA")
        assert delta < 0, f"Damaging variant should have negative delta, got {delta}"

    def test_compute_ll_model_module(self):
        logits = self._make_logits(4, "G")
        ll = _compute_ll(logits, "GGGG")
        assert ll > -0.05

    def test_empty_sequence(self):
        logits = self._make_logits(5, "A")
        ll = compute_sequence_log_likelihood(logits, "")
        assert ll == 0.0

    def test_extract_ll_from_generate_invalid_sequence_raises(self):
        import io
        import base64

        arr = self._make_logits(3, "A")
        buf = io.BytesIO()
        np.savez(buf, output_layer=arr)
        logits_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        # A blob we cannot line up with a sequence is a failed measurement, not
        # a neutral score. Returning -2.0 made delta_ll 0.0 and still read LIVE.
        with pytest.raises(InferenceUnavailableError):
            _extract_ll_from_generate({"logits": logits_b64})
        with pytest.raises(InferenceUnavailableError):
            _extract_ll_from_generate({"logits": logits_b64, "sequence": "A"})

    def test_extract_ll_from_generate_empty_response_raises(self):
        with pytest.raises(InferenceUnavailableError):
            _extract_ll_from_generate({})
        with pytest.raises(InferenceUnavailableError):
            _extract_ll_from_generate({"sequence": "ACGT", "sampled_probs": []})

    def test_extract_ll_from_generate_uses_sampled_probs(self):
        import math
        ll = _extract_ll_from_generate({"sampled_probs": [0.5, 0.25]})
        assert ll == pytest.approx((math.log(0.5) + math.log(0.25)) / 2)

    def test_extract_ll_from_generate_non_finite_probs_raise(self):
        import math

        # A non-finite probability is not a measurement either: without this the
        # mean is NaN, delta_ll is NaN, and the row is still recorded as LIVE.
        with pytest.raises(InferenceUnavailableError):
            _extract_ll_from_generate({"sampled_probs": [float("nan")]})
        with pytest.raises(InferenceUnavailableError):
            _extract_ll_from_generate({"sampled_probs": [float("inf"), 0.5]})

        ll = _extract_ll_from_generate({"sampled_probs": [0.5, 0.25]})
        assert ll == pytest.approx((math.log(0.5) + math.log(0.25)) / 2)

    def test_model_choice_does_not_leak_between_clients(self):
        import model as _m
        from model import Evo2Client

        before = _m.GENERATE_ENDPOINT
        small = Evo2Client("nvapi-test-not-a-real-key", "evo2-7b")
        default = Evo2Client("nvapi-test-not-a-real-key")
        assert "evo2-7b" in small.generate_endpoint
        assert "evo2-40b" in default.generate_endpoint
        assert _m.GENERATE_ENDPOINT == before, "module globals must not be mutated"

    def test_score_via_generate_does_not_fabricate_a_live_delta(self):
        from model import Evo2Client

        client = Evo2Client("nvapi-test-not-a-real-key")
        client._post = lambda url, payload: {"status": "ok", "sequence": "A"}
        with pytest.raises(InferenceUnavailableError):
            client._score_via_generate("ACGTACGT", "ACGTACGA")

    def test_sanitize_response_snippet_redacts_sensitive_values(self):
        text = (
            "Authorization: Bearer abc123 nvapi-secret-token "
            "path=C:\\Users\\name\\secret.txt sequence=ACGTACGTACGTACGTACGT"
        )
        sanitized = _sanitize_response_snippet(text)
        assert "abc123" not in sanitized
        assert "nvapi-secret-token" not in sanitized
        assert "secret.txt" not in sanitized
        assert "ACGTACGTACGTACGTACGT" not in sanitized


# ── Heuristic risk scoring ────────────────────────────────────────────────────

class TestHeuristicRisk:
    def test_strongly_negative_delta_high_risk(self):
        risk = _heuristic_risk(-3.0)
        assert risk > 0.85

    def test_positive_delta_low_risk(self):
        risk = _heuristic_risk(1.0)
        assert risk < 0.2

    def test_splice_site_override(self):
        risk = _heuristic_risk(0.5, "Located at canonical splice site")
        assert risk >= 0.85

    def test_risk_in_range(self):
        for delta in np.linspace(-5, 5, 20):
            r = _heuristic_risk(float(delta))
            assert 0.0 <= r <= 1.0


# ── Risk labels and colors ────────────────────────────────────────────────────

class TestRiskHelpers:
    def test_high_risk_label(self):
        assert "HIGH" in risk_label(0.90)

    def test_benign_label(self):
        assert "MINIMAL" in risk_label(0.05).upper() or "LOW" in risk_label(0.05).upper()

    def test_uncertain_label(self):
        assert "UNCERTAIN" in risk_label(0.50).upper()

    def test_colors(self):
        assert _risk_color(0.90) == "#e74c3c"
        assert _risk_color(0.50) == "#f39c12"
        assert _risk_color(0.10) == "#2ecc71"


# ── ML Scorer ─────────────────────────────────────────────────────────────────

class TestBRCAScorer:
    def test_heuristic_fallback(self):
        scorer = BRCAScorer()
        # Without a trained model, uses heuristic
        risk = scorer.predict_risk(-2.0, -2.0, -4.0)
        assert 0.0 <= risk <= 1.0

    def test_train_synthetic(self):
        scorer = BRCAScorer()
        data = build_synthetic_training_data(50, 50)
        metrics = scorer.train_on_clinvar(data, persist=False)
        assert "auc_cv_mean" in metrics
        assert metrics["auc_cv_mean"] > 0.5, "AUC should be above random chance"

    def test_trained_model_predicts(self):
        scorer = BRCAScorer()
        data = build_synthetic_training_data(100, 100)
        scorer.train_on_clinvar(data, persist=False)
        # High-delta variant should score higher risk
        risk_high = scorer.predict_risk(-3.0, -2.0, -5.0)
        risk_low = scorer.predict_risk(1.0, -1.5, -0.5)
        assert risk_high > risk_low, (
            f"High damage (Δ=-3.0) should score higher than low damage (Δ=+1.0). "
            f"Got {risk_high:.3f} vs {risk_low:.3f}"
        )

    def test_records_which_head_produced_the_score(self):
        scorer = BRCAScorer()
        scorer.model = None
        scorer.predict_risk(-1.0, -2.0, -3.0, "ACGT", "ACGA")
        assert scorer.last_scoring_head == "heuristic"

    def test_broken_rf_head_is_reported_not_swallowed(self):
        class BrokenModel:
            def predict_proba(self, X):
                raise ValueError("X has 13 features, but model expects 20")

        scorer = BRCAScorer()
        scorer.model = BrokenModel()
        risk = scorer.predict_risk(-1.0, -2.0, -3.0, "ACGT", "ACGA")
        assert risk == pytest.approx(_heuristic_risk(-1.0, ""))
        # The UI must be able to tell that the RF head did not run.
        assert scorer.last_scoring_head == "heuristic"
        assert scorer.load_error and "13 features" in scorer.load_error

    def test_feature_vector_shape(self):
        scorer = BRCAScorer()
        feats = scorer.get_features(-1.0, -2.0, -3.0, "ATCG", "TTCG")
        assert feats.shape == (1, 13)

    def test_persisted_model_loads_without_version_warning_and_predicts(self):
        if not os.path.exists(ML_MODEL_PATH):
            pytest.skip("optional persisted model artifact is not present")

        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            scorer = BRCAScorer()

        assert scorer.model is not None
        features = scorer.get_features(-1.2, -2.0, -3.2, "ATCG", "TTCG")
        direct = float(scorer.model.predict_proba(features)[0, 1])
        actual = scorer.predict_risk(-1.2, -2.0, -3.2, "ATCG", "TTCG")
        assert actual == pytest.approx(direct)


# ── Synthetic training data ───────────────────────────────────────────────────

class TestSyntheticData:
    def test_build_data(self):
        data = build_synthetic_training_data(30, 30)
        assert len(data) == 60
        labels = [d["label"] for d in data]
        assert 1 in labels and 0 in labels

    def test_pathogenic_delta_distribution(self):
        data = build_synthetic_training_data(200, 200)
        path_deltas = [d["delta_ll"] for d in data if d["label"] == 1]
        benign_deltas = [d["delta_ll"] for d in data if d["label"] == 0]
        assert np.mean(path_deltas) < np.mean(benign_deltas), (
            "Pathogenic variants should have lower mean Δ LL than benign"
        )


# ── ClinVar record parsing ────────────────────────────────────────────────────

class TestParseClinVarRecords:
    RECORDS = [
        {"uid": "1", "title": "BRCA1:c.1A>G", "gene_sort": "BRCA1",
         "clinical_significance": {"description": "Likely benign"},
         "reviewstatus": "criteria provided"},
        {"uid": "2", "title": "BRCA1:c.2T>C", "gene_sort": "BRCA1",
         "clinical_significance": {"description": "Pathogenic"},
         "reviewstatus": "reviewed by expert panel"},
        {"uid": "3", "title": "BRCA1:c.3G>A", "gene_sort": "BRCA1",
         "clinical_significance": {"description": "Uncertain significance"},
         "reviewstatus": "criteria provided"},
    ]

    def test_label_follows_the_record_not_the_query(self, monkeypatch):
        # parse_clinvar_records() always derived the label correctly; the bug
        # was the caller stamping the query label over it, so drive the caller.
        import clinvar_data as _cd

        parsed = parse_clinvar_records(self.RECORDS)
        assert dict(zip(parsed["uid"], parsed["label"])) == {"1": 0, "2": 1}

        monkeypatch.setattr(_cd, "search_clinvar_brca",
                            lambda *a, **k: ["1", "2", "3"])
        monkeypatch.setattr(_cd, "fetch_clinvar_summaries",
                            lambda *a, **k: self.RECORDS)
        monkeypatch.setattr(_cd, "_NCBI_DELAY", 0)

        df = _cd.download_brca_clinvar_dataset(max_per_class=3)
        # VUS dropped; the rest keep their own significance.
        assert sorted(df["uid"].tolist()) == ["1", "2"]
        by_uid = dict(zip(df["uid"], df["label"]))
        assert by_uid["1"] == 0, "'Likely benign' must not be labelled pathogenic"
        assert by_uid["2"] == 1

    def test_max_per_class_counts_the_resulting_labels(self, monkeypatch):
        # Both searches can return records of the same resulting label, so the
        # cap has to be applied to the labels, not once per search.
        import clinvar_data as _cd

        benign = [
            {"uid": str(i), "title": f"NM_007294.4(BRCA1):c.{i}A>G",
             "clinical_significance": {"description": "Benign"}}
            for i in range(1, 4)
        ]
        monkeypatch.setattr(_cd, "search_clinvar_brca",
                            lambda *a, **k: [r["uid"] for r in benign])
        monkeypatch.setattr(_cd, "fetch_clinvar_summaries", lambda *a, **k: benign)
        monkeypatch.setattr(_cd, "_NCBI_DELAY", 0)

        df = _cd.download_brca_clinvar_dataset(max_per_class=1)
        counts = df.groupby(["gene", "label"]).size()
        assert counts.max() == 1, f"cap exceeded: {counts.to_dict()}"


# ── Demo sequences ────────────────────────────────────────────────────────────

class TestDemoSequences:
    def test_brca1_demo(self):
        seq = get_demo_sequence("BRCA1")
        assert len(seq) >= 50
        assert all(c in "ACGT" for c in seq.upper())

    def test_brca2_demo(self):
        seq = get_demo_sequence("BRCA2")
        assert len(seq) >= 50

    def test_unknown_gene_fallback(self):
        seq = get_demo_sequence("UNKNOWNGENE")
        assert len(seq) > 0


# ── CSV export ────────────────────────────────────────────────────────────────

class TestCSVExport:
    def test_export_not_empty(self):
        records = [
            {"variant": "c.185G>A", "risk_score": 0.82, "classification": "High Risk"},
            {"variant": "c.100A>G", "risk_score": 0.12, "classification": "Benign"},
        ]
        csv_bytes = results_to_csv(records)
        assert len(csv_bytes) > 0
        text = csv_bytes.decode("utf-8")
        assert "variant" in text
        assert "c.185G>A" in text


# ── NPZ decode (no real API needed) ──────────────────────────────────────────

class TestNPZDecode:
    def test_invalid_b64_returns_none(self):
        result = _decode_npz("not_valid_base64!!!")
        assert result is None

    def test_empty_b64_returns_none(self):
        result = _decode_npz("")
        assert result is None

    def test_valid_npz(self):
        import io, base64
        arr = np.zeros((10, 512), dtype=np.float32)
        buf = io.BytesIO()
        np.savez(buf, output_layer=arr)
        b64 = base64.b64encode(buf.getvalue()).decode()
        decoded = _decode_npz(b64)
        assert decoded is not None
        assert decoded.shape == (10, 512)


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess
    result = subprocess.run(
        ["python", "-m", "pytest", __file__, "-v", "--tb=short"],
        cwd=os.path.dirname(__file__) or ".",
    )
    sys.exit(result.returncode)
