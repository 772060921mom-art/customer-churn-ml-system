from src.predict import probability_to_risk


def test_probability_to_risk():
    assert probability_to_risk(0.2) == "Low"
    assert probability_to_risk(0.5) == "Medium"
    assert probability_to_risk(0.8) == "High"
