from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_workspace_flows():
    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=45).run()
    assert not app.exception
    assert app.selectbox(key="comparison-Offline demo-ALX").value == "KAI"
    app.slider[0].set_value(600).run()
    assert not app.exception
    app.get("segmented_control")[1].set_value("Track sections").run()
    assert not app.exception
    assert app.metric[0].label == "Silhouette score"
    app.get("segmented_control")[1].set_value("Speed model").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.selectbox[-1].label == "Held-out lap"
