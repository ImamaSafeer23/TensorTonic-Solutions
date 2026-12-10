def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    top_k = recommended[:k]
    top_k = set(top_k)
    relevant = set(relevant)
    common = top_k.intersection(relevant)
    number_of_intersections = len(common)
    precision_k = number_of_intersections/k
    cardinality_of_relevant = len(relevant) # number of elements in a set = cardinality
    recall_k = number_of_intersections/cardinality_of_relevant
    return [precision_k, recall_k] # [] shows a list will ne returned, () shows a tupple will be returned
