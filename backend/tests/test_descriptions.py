"""Tests for natural-language activity descriptions."""

from app.activity.descriptions import ACTIVITY_DESCRIPTIONS, describe_activity


def test_describe_known_activities() -> None:
    assert describe_activity("waving") == "Person is waving."
    assert describe_activity("drinking") == "Person is drinking from a cup."
    assert describe_activity("typing") == "Person is typing on a laptop."
    assert describe_activity("using_phone") == "Person is talking on a phone."
    assert describe_activity("picking_up_backpack") == "Person picked up a backpack."
    assert describe_activity("smiling") == "Person is smiling."


def test_describe_unknown_label() -> None:
    assert describe_activity("unknown") == "Person's activity is unclear."
    assert describe_activity("custom_action") == "Person is custom action."


def test_all_labels_have_descriptions() -> None:
    from app.activity.labels import ACTIVITY_LABELS

    for label in ACTIVITY_LABELS:
        assert label in ACTIVITY_DESCRIPTIONS
        assert describe_activity(label).endswith(".")
