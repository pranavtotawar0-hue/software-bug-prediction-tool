from ml.features import (
    measure_change, measure_code, measure_release, remove_comments_and_strings,
)

SOURCE = '''
package shop;
import java.util.List;
import java.util.Map;

/**
 * if for while: words in comments are not decisions
 */
public class Cart {
    private String link = "http://example.com // not a comment { if";

    public Cart() { }

    public int total(List<?> items, int limit) throws Exception {
        int sum = 0;
        for (Object item : items) {
            if (item != null && sum < limit) {
                sum++;
            }
        }
        return sum > 0 ? sum : 0;
    }
}
'''


def test_counts_for_a_known_file():
    result = measure_code(SOURCE)

    assert result["methods"] == 2                 # constructor and total()
    assert result["imports"] == 2
    assert result["complexity"] == 5              # 1 + for, if, &&, ?:
    assert result["complexity_per_method"] == 2.5
    assert result["max_nesting"] == 4             # class, method, for, if
    assert result["code_lines"] == 16


def test_strings_are_not_comments():
    code = remove_comments_and_strings('String a = "http://x"; int b = 1; // note')
    assert "int b = 1;" in code
    assert "note" not in code and "http" not in code


def test_empty_file():
    result = measure_code("")
    assert result["code_lines"] == 0
    assert result["comment_ratio"] == 0
    assert result["complexity"] == 1


def test_control_blocks_are_not_methods():
    assert measure_code("void run() {\nif (a) {\n}\nwhile (b) {\n}\n}")["methods"] == 1


def test_change_counts():
    assert measure_change("a\nb\nc", "a\nb") == {"lines_added": 1, "lines_deleted": 0, "is_new": 0}
    assert measure_change("a", "a\nb\nb") == {"lines_added": 0, "lines_deleted": 2, "is_new": 0}


def test_indentation_and_moved_lines_are_not_changes():
    result = measure_change("  b\n\n  a", "a\nb")
    assert (result["lines_added"], result["lines_deleted"]) == (0, 0)


def test_new_file_counts_every_line_as_added():
    assert measure_change("a\nb", None) == {"lines_added": 2, "lines_deleted": 0, "is_new": 1}


def test_history_is_carried_across_releases():
    first = measure_release({"A.java": "class A {\n}"})
    second = measure_release({"A.java": "class A {\nint x;\n}"}, first)
    third = measure_release({"A.java": "class A {\nint x;\n}"}, second)

    features = third["A.java"]["features"]
    assert features["releases_seen"] == 2
    assert features["releases_changed"] == 1   # changed in the second, not the third
    assert features["lines_added"] == 0


def test_a_moved_file_keeps_its_history():
    source = "package org.shop;\nclass Cart {\n}"
    old = measure_release({"src/org/shop/Cart.java": source})
    new = measure_release({"core/src/org/shop/Cart.java": source}, old)

    features = new["core/src/org/shop/Cart.java"]["features"]
    assert features["is_new"] == 0
    assert features["lines_added"] == 0


def test_same_name_in_another_package_is_a_new_file():
    old = measure_release({"a/Cart.java": "package a;\nclass Cart {\n}"})
    new = measure_release({"b/Cart.java": "package b;\nclass Cart {\n}"}, old)
    assert new["b/Cart.java"]["features"]["is_new"] == 1
