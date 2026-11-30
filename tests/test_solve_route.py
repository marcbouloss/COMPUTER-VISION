"""
Route test: POST /solve

Exact input
    multipart/form-data, field "image" = "eq.png", a 420x120 PNG with the
    text "2x+4=10" drawn in black (cv2 HERSHEY_SIMPLEX, scale 2.2, thickness 5)
    on a white background.

Expected result
    HTTP 200, rendered with template "result.html" and context:
        equation  == "2x+4=10"
        answer    == "x = 3"
        num_chars == 7
    and the annotated preview image is written to static/uploads/.

What is real vs. stubbed
    Real: Flask routing, upload validation, file save, cv2 decode,
          preprocessing, segmentation, solver, annotated-image write.
    Stubbed: the CNN (predict_equation) — it needs TensorFlow plus a model
          file not at the path load_model() expects; the stub returns the
          ground-truth string only if segmentation handed it 7 characters.
          render_template — the templates/ folder is not in the repo, so we
          capture the template name and context instead of HTML.
"""
import cv2
import numpy as np
import pytest

import app as app_module

EXPECTED_EQUATION = "2x+4=10"
EXPECTED_ANSWER = "x = 3"
EXPECTED_NUM_CHARS = 7


def _equation_png() -> bytes:
    img = np.full((120, 420, 3), 255, np.uint8)
    cv2.putText(img, EXPECTED_EQUATION, (20, 85), cv2.FONT_HERSHEY_SIMPLEX,
                2.2, (0, 0, 0), 5, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "uploads").mkdir()
    app_module.app.config.update(TESTING=True, UPLOAD_FOLDER=str(tmp_path / "uploads"))

    rendered = {}

    def fake_render(name, **ctx):
        rendered["template"] = name
        rendered["ctx"] = ctx
        return f"rendered:{name}"

    def fake_predict(chars, model, boxes=None):
        assert len(chars) == EXPECTED_NUM_CHARS == len(boxes)
        return EXPECTED_EQUATION

    monkeypatch.setattr(app_module, "render_template", fake_render)
    monkeypatch.setattr(app_module, "get_model", lambda: object())
    monkeypatch.setattr(app_module, "predict_equation", fake_predict)

    with app_module.app.test_client() as c:
        c.rendered = rendered
        yield c


def test_post_solve_returns_solved_equation(client, tmp_path):
    import io

    resp = client.post(
        "/solve",
        data={"image": (io.BytesIO(_equation_png()), "eq.png")},
        content_type="multipart/form-data",
    )

    assert resp.status_code == 200
    ctx = client.rendered["ctx"]
    assert "error" not in ctx, ctx.get("error")
    assert client.rendered["template"] == "result.html"
    assert ctx["equation"] == EXPECTED_EQUATION
    assert ctx["answer"] == EXPECTED_ANSWER
    assert ctx["num_chars"] == EXPECTED_NUM_CHARS
    assert list((tmp_path / "static" / "uploads").glob("ann_*.png"))
