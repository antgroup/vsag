#  Copyright 2024-present the vsag project
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Compare sparse search modes and candidate depths on two small corpora."""

import json

import numpy as np
import pyvsag


def csr(rows):
    offsets = np.cumsum([0] + [len(row) for row in rows], dtype=np.uint32)
    terms, weights = zip(*(item for row in rows for item in sorted(row.items())))
    return offsets, np.array(terms, dtype=np.uint32), np.array(weights, dtype=np.float32)


def compare_modes():
    docs = [
        {1: 12},                       # D1 lacks required term 3.
        {1: 3, 2: 2, 3: 3, 4: 2},     # D2 satisfies A alone.
        {1: 3, 3: 3, 6: 2, 7: 3},     # D3 satisfies A and both alternatives of B.
        {7: 100},                      # D4 satisfies only B.
    ]
    build = {
        "dim": 16,
        "dtype": "sparse",
        "metric_type": "ip",
        "index_param": {
            "term_id_limit": 16,
            "window_size": 10000,
            "use_quantization": False,
            "use_reorder": True,
        },
    }
    index = pyvsag.Index("sindi_v2", json.dumps(build))
    failed = index.build(*csr(docs), np.arange(1, len(docs) + 1, dtype=np.int64))
    assert not failed
    first_pass = csr([{1: 1, 2: 1, 3: 1, 4: 0.25, 5: -1}])
    soft = {
        "slots": [{"entities": [[[1, 1]], [[2, 1]]]}, {"entities": [[[3, 1]]]}],
        "aux": [[4, 0.25], [5, -1]],
    }
    # A determines eligibility and the first-pass score. B adds 2 * max(2, 3) to D3.
    hard = {"must_terms": [1, 3]}
    rank = {"entities": [[[6, 1]], [[7, 1]]], "weight": 2}
    for name, options, expected in [
        ("Plain", {}, [(1, 12), (2, 8.5), (3, 6)]),
        ("Hard AND", hard, [(2, 8.5), (3, 6)]),
        ("Hard AND + RANK", {**hard, "rank": rank}, [(3, 12), (2, 8.5)]),
        ("Soft ANDOR", {"andor_query": soft}, [(2, 6.8), (3, 6.3), (1, -56.93)]),
    ]:
        params = json.dumps({"sindi_v2": options})
        ids, distances = index.knn_search(*first_pass, len(expected), params)
        scores = [(int(i), round(1 - float(d), 2)) for i, d in zip(ids[0], distances[0])]
        print(f"{name}  {scores}")
        assert scores == expected


def hotel_search():
    # 1/2 cities, 3 hotel, 4 family, 5/6 pool synonyms, 7 subway, 8 budget,
    # 9 playground, 10 childcare, 11 another city.
    hotels = [
        {1: 2, 2: 1, 3: 3, 4: 3, 5: 3, 7: 1},
        {2: 2, 3: 3, 4: 3, 5: 2, 6: 2, 9: 2},
        {1: 3, 3: 5, 4: 5, 7: 1, 8: 1, 10: 3},
        {3: 100, 9: 100, 11: 1},
        {1: 2, 3: 3, 4: 2, 5: 1},
    ]
    build = {
        "dim": 16,
        "dtype": "sparse",
        "metric_type": "ip",
        "index_param": {
            "term_id_limit": 16,
            "window_size": 10000,
            "use_quantization": False,
            "use_reorder": True,  # Boolean Stage 2 reads the candidates' forward vectors.
        },
    }
    index = pyvsag.Index("sindi_v2", json.dumps(build))
    failed = index.build(*csr(hotels), np.arange(1, 6, dtype=np.int64))
    assert not failed

    # The caller has already merged SHOULD and soft NOT into both first_pass and AUX.
    first_pass = csr([{1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 0.5, 7: 0.5, 8: -2}])
    expression = {
        "slots": [
            {"match_terms": [1, 2], "entities": [[[1, 1]], [[2, 1]]]},
            {"match_terms": [3], "entities": [[[3, 1]]]},
            {"soft": {"c": 3}, "entities": [[[4, 1]]]},
            {"soft": {"c": 3}, "entities": [[[5, 1], [6, 0.5]]]},
        ],
        "aux": [[7, 0.5], [8, -2]],
        "rank": {"entities": [[[9, 1]], [[10, 1]]]},
        "mu": 1,
        "epsilon": 0.01,
        "trace": True,
    }
    for depth in [2, 3, len(hotels)]:
        params = {"sindi_v2": {"n_candidate": depth, "boolean_query": expression}}
        ids, distances, stats = index.knn_search_with_statistics(*first_pass, 2, json.dumps(params))
        report = json.loads(stats[0])
        scores = [(int(i), round(1 - float(d), 2)) for i, d in zip(ids[0], distances[0])]
        print(f"N={depth}  eligible={report['boolean_eligible']}  "
              f"stage1={report['boolean_stage1']}  top2={scores}")
        assert scores == ([(1, 11.52), (3, 9.9)] if depth == 2 else [(2, 13.02), (1, 11.52)])


if __name__ == "__main__":
    compare_modes()
    hotel_search()
