from engine.assets.emoji_svg import dominant_stop, flatten, noto_path

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
<defs>
 <linearGradient id="g1"><stop offset="0" stop-color="#ff0000"/><stop offset=".2" stop-color="#00ff00"/>
  <stop offset="1" stop-color="#0000ff"/></linearGradient>
 <clipPath id="c"><path d="M0 0"/></clipPath>
</defs>
<g fill="#123456"><path d="M10 10h20v20z"/></g>
<path d="M0 0h50v50z" fill="url(#g1)"/>
<path d="M5 5h5v5z" fill="none"/>
</svg>"""


def test_gradient_flattens_to_largest_area_stop():
    import xml.etree.ElementTree as ET
    root = ET.fromstring(SVG)
    g = next(e for e in root.iter() if e.tag.endswith("linearGradient"))
    assert dominant_stop(g, {}) == "#00ff00"       # green 0.5 > blue 0.4 > red 0.1


def test_flatten_keeps_order_drops_defs_and_none_fills():
    out, layers = flatten(SVG)
    assert [layer["fill"] for layer in layers] == ["#123456", "#00ff00"]
    assert "url(#" not in out and "clipPath" not in out and 'fill="none"' not in out


def test_real_noto_emoji_flattens():
    p = noto_path("1f98b")
    if not p.exists():
        return
    out, layers = flatten(p.read_text("utf-8"))
    assert len(layers) >= 3 and "url(#" not in out
