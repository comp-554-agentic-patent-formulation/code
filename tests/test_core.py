"""Fast checks of the deterministic parts (no LLM, no embeddings).  uv run pytest -q"""

from apo import claimtext as ct
from apo.config import load_config
from apo.data import is_method_claim, split_claims
from apo.llm import clean_claim, parse_json
from apo.metrics import score_abstraction, score_breadth, score_complexity, score_detectability

CFG = load_config()


def test_split_claims_and_dependency():
    text = ("1. A method comprising: receiving a signal; and filtering the signal. "
            "2. The method of claim 1, wherein the signal is optical. "
            "3. A device comprising a sensor.")
    claims = split_claims(text)
    assert [c["number"] for c in claims] == [1, 2, 3]
    assert [c["independent"] for c in claims] == [True, False, True]
    assert is_method_claim(claims[0]["text"]) and not is_method_claim(claims[2]["text"])


def test_antecedent_basis():
    good = ct.analyze("A method comprising: receiving a signal from a sensor; and filtering the signal.")
    bad = ct.analyze("A method comprising: receiving a signal; and storing the result in the buffer.")
    assert good.antecedent_errors == []
    assert set(bad.antecedent_errors) == {"the result", "the buffer"}


def test_breadth_prefers_shorter_fewer_limitations():
    short = ct.analyze("A method comprising: receiving a signal; and filtering the signal.")
    long = ct.analyze("A method comprising: receiving a signal of exactly 5 mm wavelength; wherein the signal "
                      "consisting of light; filtering the signal only at 20 Hz; and storing the signal; and "
                      "displaying the signal; and transmitting the signal.")
    assert score_breadth(short, CFG)[0] > score_breadth(long, CFG)[0]


def test_complexity_flags_vague_language():
    clean = ct.analyze("A method comprising: receiving a signal; and filtering the signal.")
    vague = ct.analyze("A method comprising: receiving a substantially large signal, such as light; and "
                       "filtering the output and/or the noise.")
    assert score_complexity(vague, CFG)[0] > score_complexity(clean, CFG)[0]


def test_abstraction_and_detectability_directions():
    business = ct.analyze("A method comprising: receiving transaction data; calculating a risk score for a "
                          "customer; and determining a price for an insurance contract based on the score.")
    physical = ct.analyze("A method comprising: heating a silicon substrate to a temperature; depositing an "
                          "oxide layer on the substrate; and etching the layer with a plasma.")
    assert score_abstraction(business, CFG)[0] > score_abstraction(physical, CFG)[0]
    hidden = ct.analyze("A method comprising: computing a hash of a key; and storing the hash in a memory.")
    visible = ct.analyze("A method comprising: displaying an alert on a screen; and transmitting a message.")
    assert score_detectability(visible, CFG)[0] > score_detectability(hidden, CFG)[0]


def test_scores_in_unit_interval():
    a = ct.analyze("A method comprising: receiving data; and processing the data to generate an output.")
    for fn in (score_breadth, score_complexity, score_abstraction, score_detectability):
        v = fn(a, CFG)[0]
        assert 0.0 <= v <= 1.0


def test_llm_output_cleaning():
    assert clean_claim("Revised claim:\n1. A method comprising: doing a thing\n\nChanges made: x") == \
        "A method comprising: doing a thing."
    assert parse_json('Sure! ```json\n{"a": 1}\n```') == {"a": 1}
