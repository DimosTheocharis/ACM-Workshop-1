def is_close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def points_close(points_a, points_b, tol=1e-6):
    if len(points_a) != len(points_b):
        return False
    for p, q in zip(points_a, points_b):
        if len(p) != len(q):
            return False
        for a, b in zip(p, q):
            if not is_close(a, b, tol):
                return False
    return True


def passed():
    print("\033[92mAll tests passed!\033[0m")


def euclidian_distance_test(target):
    cases = [
        ([1, 2], [3, 4], 2.8284271247461903),
        ([0, 0], [0, 0], 0.0),
        ([1, 1], [4, 5], 5.0),
        ([-1, -2], [-3, -4], 2.8284271247461903),
        ([1, 2, 3], [4, 5, 6], 5.196152422706632),
        ([2.5], [-1.5], 4.0),
    ]
    for p1, p2, expected in cases:
        result = target(p1, p2)
        assert isinstance(result, (int, float)), f"Wrong type. Expected a number, got: {type(result)}"
        assert is_close(result, expected), f"Wrong value for {p1}, {p2}. Expected: {expected}, got: {result}"
    assert is_close(target([1, 2], [3, 4]), target([3, 4], [1, 2])), "Distance must be symmetric"
    assert is_close(target([1, 2], [4, 6]), 5.0), "Wrong value for the example in the description: (1, 2) and (4, 6) must have distance 5"

    passed()


def find_closest_centroids_test(target):
    X = [[-1, -1], [-1.5, -1.5], [-1.5, -1],
         [2, 2], [2.5, 2.5], [2, 2.5]]
    initial_centroids = [[-1, -1], [2, 2]]
    idx = target(X, initial_centroids)
    expected = [0, 0, 0, 1, 1, 1]
    assert isinstance(idx, list), f"Wrong type. Expected a list, got: {type(idx)}"
    assert len(idx) == len(X), f"Wrong length. Expected: {len(X)}, got: {len(idx)}"
    assert idx == expected, f"Wrong values. Expected: {expected}, got: {idx}"

    X = [[-1, -1], [-1.5, -1.5], [-1.5, 1],
         [-1, 1.5], [2.5, 1.5], [2, 2]]
    initial_centroids = [[2.5, 2], [-1, -1], [-1.5, 1.0]]
    idx = target(X, initial_centroids)
    expected = [1, 1, 2, 2, 0, 0]
    assert len(idx) == len(X), f"Wrong length. Expected: {len(X)}, got: {len(idx)}"
    assert idx == expected, f"Wrong values. Expected: {expected}, got: {idx}"

    X = [[-1, -1], [-1.5, -1.5], [-1.5, 1],
         [-1, 1.5], [2.5, 1.5], [-1.1, -1.7], [-1.6, 1.2]]
    initial_centroids = [[2.5, 2], [-1, -1], [-1.5, 1.0]]
    idx = target(X, initial_centroids)
    expected = [1, 1, 2, 2, 0, 1, 2]
    assert len(idx) == len(X), f"Wrong length. Expected: {len(X)}, got: {len(idx)}"
    assert idx == expected, f"Wrong values. Expected: {expected}, got: {idx}"

    for i in idx:
        assert isinstance(i, int), f"Indices must be integers, got: {type(i)}"

    X = [[1, 1], [5, 4], [2, 3]]
    centroids = [[1, 2], [5, 5]]
    idx = target(X, centroids)
    assert idx == [0, 1, 0], f"Wrong values for the example in the description. Expected: [0, 1, 0], got: {idx}"

    passed()


def compute_centroids_test(target):
    X = [[-1, -1], [-1.5, -1.5], [-1.5, 1],
         [-1, 1.5], [2.5, 1.5], [-1.1, -1.7], [-1.6, 1.2]]
    idx = [1, 1, 1, 0, 0, 0, 2]
    K = 3
    centroids = target(X, idx, K)
    expected = [[0.13333333, 0.43333333],
                [-1.33333333, -0.5],
                [-1.6, 1.2]]
    assert isinstance(centroids, list), f"Wrong type. Expected a list, got: {type(centroids)}"
    assert len(centroids) == K, f"Wrong number of centroids. Expected: {K}, got: {len(centroids)}"
    for c in centroids:
        assert len(c) == len(X[0]), f"Wrong centroid size. Expected: {len(X[0])}, got: {len(c)}"
    assert points_close(centroids, expected, 1e-6), f"Wrong values. Expected: {expected}, got: {centroids}"

    X = [[2, 2.5], [2.5, 2.5], [-1.5, -1.5],
         [2, 2], [-1.5, -1], [-1, -1]]
    idx = [0, 0, 1, 0, 1, 1]
    K = 2
    centroids = target(X, idx, K)
    expected = [[2.16666667, 2.33333333],
                [-1.33333333, -1.16666667]]
    assert len(centroids) == K, f"Wrong number of centroids. Expected: {K}, got: {len(centroids)}"
    assert points_close(centroids, expected, 1e-6), f"Wrong values. Expected: {expected}, got: {centroids}"

    X = [[1, 2, 3], [3, 4, 5], [10, 10, 10]]
    idx = [0, 0, 1]
    K = 2
    centroids = target(X, idx, K)
    expected = [[2.0, 3.0, 4.0], [10.0, 10.0, 10.0]]
    assert points_close(centroids, expected), f"Wrong values. Expected: {expected}, got: {centroids}"

    X = [[1, 1], [5, 4], [2, 3]]
    centroids = target(X, [0, 1, 0], 2)
    assert points_close(centroids, [[1.5, 2.0], [5.0, 4.0]]), \
        f"Wrong values for the example in the description. Expected: [[1.5, 2.0], [5.0, 4.0]], got: {centroids}"

    passed()


def compute_cost_test(target):
    X = [[0, 0], [2, 0], [10, 10], [12, 10]]
    idx = [0, 0, 1, 1]
    centroids = [[1, 0], [11, 10]]
    cost = target(X, idx, centroids)
    assert isinstance(cost, (int, float)), f"Wrong type. Expected a number, got: {type(cost)}"
    assert is_close(cost, 1.0), f"Wrong value. Expected: 1.0, got: {cost}"

    X = [[1, 1], [4, 5]]
    idx = [0, 0]
    centroids = [[1, 1]]
    cost = target(X, idx, centroids)
    assert is_close(cost, 12.5), f"Wrong value. Expected: 12.5, got: {cost}"

    X = [[3, 3], [3, 3]]
    idx = [0, 0]
    centroids = [[3, 3]]
    cost = target(X, idx, centroids)
    assert is_close(cost, 0.0), f"Wrong value. Expected: 0.0, got: {cost}"

    X = [[1, 1], [5, 4], [2, 3]]
    cost = target(X, [0, 1, 0], [[1.5, 2], [5, 4]])
    assert is_close(cost, 2.5 / 3), f"Wrong value for the example in the description. Expected: 0.8333, got: {cost}"

    passed()

