"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = 180
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_every_select_slider_option_does_not_raise():
    import hmd_constants as C

    first = _fresh_app()
    options = {0: C.SPACING_CHOICES, 1: C.ASSUMED_CHOICES}
    assert len(first.select_slider) == 2
    for index, choices in options.items():
        for option in choices:
            at = _fresh_app()
            at.select_slider[index].set_value(option).run(timeout=TIMEOUT)
            assert not at.exception, (index, option, [str(e) for e in at.exception])


def test_extreme_combination_does_not_raise():
    at = _fresh_app()
    for s in at.slider:
        s.set_value(s.max)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    for s in at.slider:
        s.set_value(s.min)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_the_experiment_texts_follow_the_curves():
    """Bei 30 m Straßenabstand liegen Glätter und Viterbi nicht „dicht beieinander“: der Text muss den Abstand der Kurven nennen."""
    at = _fresh_app()
    at.select_slider(key="spacing_select").set_value(30).run(timeout=TIMEOUT)
    at.button(key="run_sigma").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    text = next(i.value for i in at.info if i.value.startswith("Bei 30 m Rauschen"))
    assert "dicht beieinander" not in text and "höchstens 11,8 Punkte auseinander" in text and "bei jeder Stufe vorn" in text


def test_the_spacing_text_does_not_claim_a_fall_or_noise_that_is_not_there():
    """Bei 60 m Rauschen steigt die Trefferquote des Filters im engen Netz (14 auf 18 %); bei 20 m liegen die Straßen (30 m) nicht näher als das Rauschen."""
    def text_for(sigma):
        at = _fresh_app()
        at.slider(key="sigma_slider").set_value(sigma).run(timeout=TIMEOUT)
        at.button(key="run_spacing").click().run(timeout=TIMEOUT)
        assert not at.exception, [str(e) for e in at.exception]
        return next(i.value for i in at.info if "Straßenabstand erreicht der Glätter" in i.value)

    assert "Der Filter steigt" in text_for(60.0)
    default = text_for(20.0)
    assert "Der Filter fällt" in default and "als das GPS-Rauschen" not in default


def test_experiment_buttons_compute_and_show_their_verdict():
    checks = (("run_sigma", "Glätter und Viterbi liegen"), ("run_spacing", "Straßenabstand erreicht der Glätter"), ("run_calibration", "Selbstprüfung"))
    for key, marker in checks:
        at = _fresh_app()
        at.button(key=key).click().run(timeout=TIMEOUT)
        assert not at.exception, (key, [str(e) for e in at.exception])
        assert any(marker in i.value for i in at.info), key
