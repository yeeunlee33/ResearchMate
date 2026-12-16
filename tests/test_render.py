from researchmate.render import bold_html


def test_bold_before_hangul_after_punctuation():
    s = bold_html("**11월 33.1만대(-5.9% YoY)**였다")
    assert s == "<strong>11월 33.1만대(-5.9% YoY)</strong>였다"


def test_plain_and_multiple_bold():
    assert bold_html("변화 없음") == "변화 없음"
    assert bold_html("**A** 와 **B**") == "<strong>A</strong> 와 <strong>B</strong>"


def test_html_in_answer_is_escaped():
    assert bold_html("<script>x</script> **굵게**") == "&lt;script>x&lt;/script> <strong>굵게</strong>"


def test_bold_does_not_span_lines():
    assert bold_html("**앞\n뒤**") == "**앞\n뒤**"
