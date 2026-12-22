from utils.faces import split_suspicious


def test_only_faces_at_or_above_threshold_are_suspicious():
    assert split_suspicious([0.1, 0.9, 0.4, 0.39], threshold=0.4, limit=3) == ([1, 2], [3, 0])


def test_at_most_limit_faces():
    assert split_suspicious([0.5, 0.6, 0.7, 0.8], threshold=0.4, limit=3) == ([3, 2, 1], [0])


def test_no_suspicious_faces():
    assert split_suspicious([0.1, 0.3], threshold=0.4, limit=3) == ([], [1, 0])
