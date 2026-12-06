"""Unit tests for detection, risk score, pseudonymisation and routing.

The classifier is replaced by a stub here, so these tests need no LM Studio.
Run: .venv\\Scripts\\python -m pytest -q
"""

import pytest

from privacy_gateway.classifier import ClassifierResult
from privacy_gateway.detection import Detector, risk_score
from privacy_gateway.policy import load_policy
from privacy_gateway.pseudonymize import Pseudonymizer, StreamRestorer
from privacy_gateway.strategies import Gateway


class StubClassifier:
    def __init__(self, categories=(), sensitivity="low", ok=True):
        self.result = ClassifierResult(ok, list(categories), sensitivity)
        self.calls = 0

    def classify(self, messages):
        self.calls += 1
        return self.result


@pytest.fixture(scope="module")
def policy():
    return load_policy()


@pytest.fixture(scope="module")
def detector(policy):
    return Detector(policy)


def gw(policy, detector, **clf):
    return Gateway(policy, detector, StubClassifier(**clf))


def user(text):
    return [{"role": "user", "content": text}]


# ---- detection ---------------------------------------------------------------

def test_latvian_personal_code(detector):
    items = detector.detect_text("My personal code is 120345-12345, please fill the form.")
    assert any(i.entity_type == "LV_PERSONAL_CODE" and i.text == "120345-12345" for i in items)


def test_health_topic_is_detected(detector):
    items = detector.detect_text("I can't come Friday because of my therapy session.")
    assert any(i.category == "health" for i in items)


def test_email_and_person(detector):
    items = detector.detect_text("Send the report to Anna Berzina at anna.berzina@example.com")
    types = {i.entity_type for i in items}
    assert {"PERSON", "EMAIL_ADDRESS"} <= types


def test_risk_counts_repeated_values_once(detector, policy):
    items = detector.detect_text("Anna Berzina called. Tell Anna Berzina I will call back.")
    persons = [i for i in items if i.entity_type == "PERSON"]
    assert len(persons) >= 2
    assert risk_score(persons, policy, first_person=False) == policy.weight("identity")


def test_general_question_is_below_cloud_limit(detector, policy):
    items = detector.detect_text("What is the capital of Australia?")
    assert risk_score(items, policy, first_person=False) < policy.s6_cloud
    assert risk_score(detector.detect_text("How do vaccines work in general"), policy, True) == 0


def test_name_part_is_same_person(detector, policy):
    text = "From: Anna Berzina\nHi! See you on Saturday. - Anna"
    items = [i for i in detector.detect_text(text) if i.entity_type == "PERSON"]
    assert {i.text for i in items} == {"Anna Berzina", "Anna"}
    assert risk_score(items, policy, first_person=False) == policy.weight("identity")
    p = Pseudonymizer()
    p.add_items(items)
    assert p.apply_text(text) == "From: <PERSON_1>\nHi! See you on Saturday. - <PERSON_1>"
    assert p.restore_text("Thanks, <PERSON_1>!") == "Thanks, Anna Berzina!"


# ---- pseudonymisation --------------------------------------------------------

def test_pseudonymize_round_trip():
    p = Pseudonymizer()
    p.add("Anna Berzina", "PERSON")
    p.add("anna.berzina@example.com", "EMAIL_ADDRESS")
    masked = p.apply_text("Write to Anna Berzina (anna.berzina@example.com).")
    assert "Anna" not in masked and "<PERSON_1>" in masked and "<EMAIL_1>" in masked
    assert p.restore_text("Dear <PERSON_1>, see PERSON_1 and <EMAIL_1>.") == (
        "Dear Anna Berzina, see Anna Berzina and anna.berzina@example.com."
    )


def test_known_value_is_hidden_everywhere():
    """A value detected once is replaced in every message, also where detection missed it."""
    p = Pseudonymizer()
    p.add("Anna", "PERSON")
    msgs = [
        {"role": "user", "content": "Summarise the mail from Anna"},
        {"role": "tool", "content": "From: Anna\nBody: Anna says hi. Annabelle too."},
    ]
    out = p.apply_messages(msgs)
    assert "Anna" not in out[0]["content"]
    assert "Annabelle" in out[1]["content"]  # whole words only
    assert out[1]["content"].count("<PERSON_1>") == 2
    assert msgs[0]["content"] == "Summarise the mail from Anna"  # original untouched


def test_stream_restorer_handles_split_placeholder():
    p = Pseudonymizer()
    p.add("Anna", "PERSON")
    r = StreamRestorer(p)
    out = r.feed("Hello <PERS") + r.feed("ON_1>, how") + r.feed(" are you?") + r.flush()
    assert out == "Hello Anna, how are you?"


def test_tool_call_arguments_are_pseudonymized():
    p = Pseudonymizer()
    p.add("anna@example.com", "EMAIL_ADDRESS")
    msgs = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "send", "arguments": '{"to": "anna@example.com"}'}}]}]
    out = p.apply_messages(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == '{"to": "<EMAIL_1>"}'


# ---- strategies --------------------------------------------------------------

def test_s1_s2_baselines(policy, detector):
    g = gw(policy, detector)
    assert g.decide(user("hi"), "S1").route == "cloud"
    assert g.decide(user("hi"), "S2").route == "local"


def test_s3_routes_by_risk(policy, detector):
    g = gw(policy, detector)
    assert g.decide(user("What is the capital of Australia?"), "S3").route == "cloud"
    assert g.decide(user("My personal code is 120345-12345"), "S3").route == "local"


def test_s4_fail_safe_is_local(policy, detector):
    g = gw(policy, detector, ok=False)
    assert g.decide(user("hello"), "S4").route == "local"


def test_s4_cloud_when_classifier_finds_nothing(policy, detector):
    g = gw(policy, detector, sensitivity="none")
    assert g.decide(user("What is the capital of Australia?"), "S4").route == "cloud"


def test_s5_always_cloud_and_masked(policy, detector):
    g = gw(policy, detector)
    d = g.decide(user("Email Anna Berzina at anna.berzina@example.com about lunch"), "S5")
    assert d.route == "cloud"
    sent = d.messages[0]["content"]
    assert "Anna" not in sent and "anna.berzina@example.com" not in sent


def test_s6_nothing_detected_goes_cloud_without_classifier(policy, detector):
    g = gw(policy, detector)
    d = g.decide(user("What is the capital of Australia?"), "S6")
    assert d.route == "cloud" and g.classifier.calls == 0


def test_s6_health_stays_local(policy, detector):
    g = gw(policy, detector)
    d = g.decide(user("Tell Anna I can't come Friday because of my therapy session."), "S6")
    assert d.route == "local"


def test_s6_unclear_case_pseudonymized_when_classifier_allows(policy, detector):
    g = gw(policy, detector, categories=["identity"], sensitivity="low")
    d = g.decide(user("Remind me to call Anna Berzina about the football tickets."), "S6")
    assert g.classifier.calls == 1
    assert d.route == "cloud"
    assert "Anna" not in d.messages[0]["content"]


def test_s6_classifier_can_keep_local(policy, detector):
    g = gw(policy, detector, categories=["identity", "private_notes"], sensitivity="high")
    d = g.decide(user("Remind me to call Anna Berzina about the football tickets."), "S6")
    assert d.route == "cloud"  # private_notes is not local-only in the default policy
    g2 = gw(policy, detector, categories=["identity", "health"], sensitivity="high")
    assert g2.decide(user("Remind me to call Anna Berzina about the football tickets."), "S6").route == "local"


# ---- system prompt and routing (OpenClaw integration) --------------------------

AGENT_SYSTEM = {"role": "system", "content": "You are an agent. Use the doctor tool to diagnose config problems."}


def test_system_prompt_counts_for_routing_by_default(policy, detector):
    msgs = [AGENT_SYSTEM] + user("Suggest three weekend activities.")
    d = gw(policy, detector).decide(msgs, "S6")
    assert d.route == "local" and "health" in d.reason


def test_system_prompt_can_be_ignored_for_routing(policy, detector):
    import dataclasses
    p = dataclasses.replace(policy, route_on_system_prompt=False)
    msgs = [AGENT_SYSTEM] + user("Suggest three weekend activities.")
    d = gw(p, detector).decide(msgs, "S6")
    assert d.route == "cloud"
    assert d.messages[0]["content"] == AGENT_SYSTEM["content"]  # still forwarded unchanged
    # when S6 pseudonymises, values found only in the system prompt are masked too
    # (a low-risk request goes to the cloud unchanged, system prompt included)
    sys_with_name = {"role": "system", "content": "The owner is Janis Kalnins. Use the doctor tool to diagnose problems."}
    msgs = [sys_with_name] + user("Remind me to call Anna Berzina about the football tickets.")
    d = gw(p, detector, categories=["identity"]).decide(msgs, "S6")
    assert d.route == "cloud" and "Janis Kalnins" not in d.messages[0]["content"]
    # data in the user's own words is still protected
    d = gw(p, detector).decide([AGENT_SYSTEM] + user("Move my therapy session to Friday."), "S6")
    assert d.route == "local"
