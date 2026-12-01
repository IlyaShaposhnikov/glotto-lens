from glotto_lens.chapters import Block, parse_chapter, text_coverage

HTML = """<html><body><div dir="ltr" id="description">
<h2 class="heading-1"><a name="1._Types"></a>1. Types</h2>
<p class="Textbody">The <a class="Language" href="http://wals.info/languoid/lect/wals_code_eng"
title="view language details">English</a> sentence in (1). </p>
<blockquote class="example"><p class="example-start">(1) </p>
<div><table class="table table-hover">
<tr><td><p class="Standard"><i>[The dog] </i></p></td>
<td><p class="Standard"><i>chased </i></p></td></tr>
<tr><td><p class="Standard">S </p></td><td><p class="Standard">V </p></td></tr>
<tr><td colspan="2"> </td></tr>
</table></div>
<p class="example-end"></p></blockquote>
<h3 class="heading-2">1.1 Values</h3>
<div><table class="table table-hover values" id="value-table-81A"><caption><a name="81A"></a>
<b>Values of Map 81A.</b> Order of Subject, Object and Verb</caption>__values_81A__</table></div>
<figure><img alt="" class="figure" src="data:image/png;base64,AAAA"/><br/>
<figcaption><b>Figure 1: </b>Histogram</figcaption></figure>
<h2 class="heading-1">2. Distribution</h2>
<p class="Firstlineindent">Both <a class="Language" href="http://wals.info/languoid/lect/wals_code_jpn">Japanese</a>
and <a class="Language" href="http://wals.info/languoid/lect/wals_code_eng">English</a>.</p>
</div></body></html>"""


def test_blocks_keep_order_kind_and_heading_path():
    blocks = parse_chapter(HTML)
    assert [(block.kind, block.section) for block in blocks] == [
        ("paragraph", "1. Types"),
        ("example", "1. Types"),
        ("values", "1. Types / 1.1 Values"),
        ("figure", "1. Types / 1.1 Values"),
        ("paragraph", "2. Distribution"),
    ]


def test_example_is_rendered_line_by_line():
    example = parse_chapter(HTML)[1]
    assert example.text == "(1)\n[The dog] chased\nS V"


def test_value_table_keeps_feature_id_without_placeholder():
    values = parse_chapter(HTML)[2]
    assert values.feature == "81A"
    assert values.text == "Values of Map 81A. Order of Subject, Object and Verb"


def test_linked_languages_are_collected_without_duplicates():
    blocks = parse_chapter(HTML)
    assert blocks[0].languages == ("eng",)
    assert blocks[4].languages == ("jpn", "eng")


def test_embedded_image_data_is_dropped():
    assert all("base64" not in block.text for block in parse_chapter(HTML))


def test_plain_text_chapter_becomes_one_paragraph():
    assert parse_chapter("Just  plain\ntext.") == [Block("paragraph", "", "Just plain text.")]


def test_fallback_uses_only_the_description_container():
    html = '<nav>Menu</nav><div id="description"><span>Only  text</span></div>'
    assert parse_chapter(html) == [Block("paragraph", "", "Only text")]


def test_the_whole_example_is_kept():
    html = """<div id="description"><p>Two examples follow.</p>
<blockquote class="example"><p class="example-start">(2) a. Lezgian</p>
<div><table><tr><td>Alfija-di</td><td>maq'ala</td></tr></table></div>
<p class="example-start">b. Lezgian</p>
<div><table><tr><td>Alfija</td><td>q̃e-na</td></tr></table></div>
<p>'Alfija wrote <i>an</i> article.'</p>
Source: <a href="#ref">Haspelmath 1993</a>, p. 90
<p class="example-end"></p></blockquote></div>"""
    assert parse_chapter(html)[1] == Block(
        "example",
        "",
        "(2) a. Lezgian\nAlfija-di maq'ala\nb. Lezgian\nAlfija q̃e-na\n"
        "'Alfija wrote an article.'\nSource: Haspelmath 1993, p. 90",
    )


def test_list_items_are_paragraphs_without_repeating_nested_text():
    html = """<div id="description"><h2>3. Types</h2><p>The types are:</p>
<ul><li>type A, as in <a class="Language" href="x/wals_code_eng">English</a>;</li>
<li>type B<ul><li>with a subtype</li></ul></li>
<li><p>type C in a paragraph</p></li></ul>
<p>A list <ul><li>inside a paragraph</li></ul> stays in it.</p></div>"""
    blocks = parse_chapter(html)
    assert [(block.kind, block.text) for block in blocks] == [
        ("paragraph", "The types are:"),
        ("paragraph", "type A, as in English;"),
        ("paragraph", "type B"),
        ("paragraph", "with a subtype"),
        ("paragraph", "type C in a paragraph"),
        ("paragraph", "A list inside a paragraph stays in it."),
    ]
    assert {block.section for block in blocks} == {"3. Types"}
    assert blocks[1].languages == ("eng",)


def test_a_plain_table_keeps_its_caption():
    html = (
        '<div id="description"><table><caption>Table 2. Case markers</caption>'
        "<tr><th>Case</th><th>Suffix</th></tr><tr><td>Genitive</td><td>-in</td></tr>"
        "</table></div>"
    )
    assert parse_chapter(html) == [
        Block("table", "", "Table 2. Case markers\nCase Suffix\nGenitive -in")
    ]


def test_text_coverage_counts_only_text_no_block_keeps():
    kept, lost = text_coverage(HTML)
    assert lost == []  # value table rows are left out on purpose, not lost
    assert kept == len("".join(" ".join(b.text for b in parse_chapter(HTML)).split())) + len(
        "1.Types1.1Values2.Distribution"
    )
    html = (
        '<div id="description"><h2>1. Intro</h2><p>Kept.</p><div>Stray text</div>'
        "<h5>Small heading</h5><!-- a comment --><figure><p>Figure note</p>"
        "<figcaption>Caption</figcaption></figure></div>"
    )
    assert text_coverage(html) == (
        len("1.IntroKept.Caption"),
        ["Stray text", "Small heading", "Figure note"],
    )
    assert text_coverage("Just  plain\ntext.") == (len("Justplaintext."), [])


TABLE_OF_CONTENTS = """<div id="description">
<h3><a name="Table_of_contents."></a>Table of contents.</h3>
<ul class="nav nav-tabs nav-stacked" id="tableofcontent">
<li><a href="#143A">143A: Order of Negative Morpheme and Verb</a></li>
<li><a href="#143B">143B: Obligatory Double Negation</a></li></ul>
<p>This chapter examines negative morphemes.</p>
<h2>Map 143A: Order of Negative Morpheme and Verb</h2><h3>A1. Defining the values</h3>
<p>Type 1 is NegV.</p><ul><li>a list item stays</li></ul></div>"""


def test_the_table_of_contents_is_left_out():
    assert [(block.section, block.text) for block in parse_chapter(TABLE_OF_CONTENTS)] == [
        ("", "This chapter examines negative morphemes."),
        (
            "Map 143A: Order of Negative Morpheme and Verb / A1. Defining the values",
            "Type 1 is NegV.",
        ),
        (
            "Map 143A: Order of Negative Morpheme and Verb / A1. Defining the values",
            "a list item stays",
        ),
    ]
    kept, lost = text_coverage(TABLE_OF_CONTENTS)  # neither kept nor lost
    assert lost == []
    assert kept == len(
        "Thischapterexaminesnegativemorphemes."
        "Map143A:OrderofNegativeMorphemeandVerbA1.DefiningthevaluesType1isNegV.alistitemstays"
    )
