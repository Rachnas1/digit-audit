from audit import evaluate

def test_direction():
    assert evaluate([2, 2, 3], [7, 7, 3])[1] == "2 → 7 (2)"

def test_perfect():
    assert evaluate([1, 2], [1, 2]) == (1, "None")
