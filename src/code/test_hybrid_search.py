"""ponytail自我檢查：RRF融合排序、縣市偵測這兩塊純邏輯對不對，不需要真正的
BM25/Chroma資料跑得動。"""
import hybrid_search
from hybrid_search import detect_cities, detect_types, rrf_fuse


def test_rrf_fuse_prefers_doc_ranked_high_in_both():
    # 原本用"a","b"完全平手的分數斷言"fused[0] in (a,b)"，這種寫法測不出加總邏輯
    # 錯誤(Codex複核抓到)——換成"d"在兩份排名都墊底、明確該排最後，斷言精確位置。
    fused = rrf_fuse([["a", "b", "c", "d"], ["b", "a", "c", "d"]])
    assert fused[-1] == "d"
    assert set(fused[:2]) == {"a", "b"}  # a、b互相平手排前兩名，順序不特別斷言


def test_rrf_fuse_exact_scores_no_ties():
    # 完全不平手的case，直接核對精確順序，確保加總公式沒有off-by-one。
    fused = rrf_fuse([["a", "b", "c"]], k=1)
    assert fused == ["a", "b", "c"]


def test_rrf_fuse_doc_missing_from_one_ranking_still_included():
    fused = rrf_fuse([["a", "b"], ["c"]])
    assert set(fused) == {"a", "b", "c"}


def test_rrf_fuse_empty_rankings_returns_empty():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_detect_cities_single_match():
    assert detect_cities("高雄的海邊景點") == ["高雄市"]


def test_detect_cities_ambiguous_bare_name_returns_both():
    matched = detect_cities("新竹室內親子景點")
    assert set(matched) == {"新竹市", "新竹縣"}


def test_detect_cities_exact_full_name_not_widened():
    """Codex複核抓到的真bug：query明確寫「新竹市」時，原本的邏輯還是會因為比對用
    去掉市/縣的裸名而錯誤放寬成新竹市+新竹縣都算。寫出完整縣市名時只該精確匹配那個。"""
    assert detect_cities("新竹市科學園區附近住宿") == ["新竹市"]
    assert detect_cities("新竹縣內灣老街景點") == ["新竹縣"]
    assert detect_cities("嘉義市區美食小吃") == ["嘉義市"]
    assert detect_cities("嘉義縣阿里山森林景點") == ["嘉義縣"]


def test_detect_cities_no_match_returns_none():
    assert detect_cities("室內景點推薦") is None


def test_detect_cities_handles_tai_variant_character():
    """全台22縣市手動驗收發現的坑：CITY_ZH用正式「臺」字，但口語打「台」，
    兩字字面不同，比對前沒正規化就會漏偵測（見hybrid_search.py裡_normalize_tai）。"""
    assert detect_cities("台北信義區文青咖啡廳") == ["臺北市"]
    assert detect_cities("台中文創園區景點") == ["臺中市"]
    assert detect_cities("台南孔廟古蹟景點") == ["臺南市"]
    assert detect_cities("台東池上稻田景點") == ["臺東縣"]


def test_detect_cities_known_alias():
    """馬祖是連江縣的俗名，字面上完全不同，靠手動別名表補上。"""
    assert detect_cities("馬祖藍眼淚景點") == ["連江縣"]


def test_detect_cities_multi_city_query():
    matched = detect_cities("台北到台南自由行景點")
    assert set(matched) == {"臺北市", "臺南市"}


def test_detect_types_single():
    assert detect_types("高雄素食餐廳") == ["restaurant"]
    assert detect_types("可以帶狗一起住的民宿") == ["lodging"]
    assert detect_types("屏東哪裡可以玩水") == ["attraction"]


def test_detect_types_multiple_is_union():
    assert set(detect_types("老街附近的餐廳")) == {"restaurant", "attraction"}


def test_detect_types_unclear_returns_none():
    assert detect_types("苗栗採草莓") is None


def test_detect_types_no_false_hit_on_substrings():
    assert detect_types("原住民文化體驗") is None  # 「住」不算住宿
    assert detect_types("礁溪溫泉飯店") == ["lodging"]  # 「飯」不算餐廳


def test_search_passes_city_and_type_to_both_retrievers(monkeypatch):
    seen = []
    for name in ("_vector_search", "_bm25_search"):
        monkeypatch.setattr(hybrid_search, name, lambda q, k, c, t, v, name=name: seen.append((name, c, t, v)) or [])
    hybrid_search.search.__wrapped__("高雄素食餐廳")
    assert seen == [
        ("_vector_search", ["高雄市"], ["restaurant"], True),
        ("_bm25_search", ["高雄市"], ["restaurant"], True),
    ]


def test_bm25_search_applies_city_and_type(monkeypatch):
    metadatas = [
        {"city": "高雄市", "type": "lodging"},
        {"city": "臺南市", "type": "restaurant"},
        {"city": "高雄市", "type": "restaurant"},
    ]

    class FakeBM25:
        def get_scores(self, _tokens):
            return [3.0, 2.0, 1.0]

    index = {"bm25": FakeBM25(), "ids": ["a", "b", "c"], "metadatas": metadatas}
    monkeypatch.setattr(hybrid_search.bm25_util, "load", lambda: index)
    monkeypatch.setattr(hybrid_search.bm25_util, "tokenize", lambda q: [q])
    assert hybrid_search._bm25_search("x", 5, ["高雄市"], ["restaurant"]) == ["c"]
    assert hybrid_search._bm25_search("x", 5, None, None) == ["a", "b", "c"]
    assert hybrid_search._bm25_search("x", 5, ["臺南市"], ["lodging"]) == []


def test_vector_search_builds_where_clause(monkeypatch):
    seen = []

    class FakeCollection:
        def query(self, **kwargs):
            seen.append(kwargs["where"])
            return {"ids": [[]]}

    monkeypatch.setattr(hybrid_search, "_get_collection", FakeCollection)
    hybrid_search._vector_search("x", 5, ["高雄市"], ["restaurant"])
    hybrid_search._vector_search("x", 5, None, ["restaurant"])
    hybrid_search._vector_search("x", 5, None, None)
    assert seen == [
        {"$and": [{"city": {"$in": ["高雄市"]}}, {"type": {"$in": ["restaurant"]}}]},
        {"type": {"$in": ["restaurant"]}},
        None,
    ]


def test_vegetarian_query_keeps_only_docs_mentioning_it(monkeypatch):
    assert hybrid_search.wants_vegetarian("高雄有什麼蔬食餐廳")
    assert not hybrid_search.wants_vegetarian("樸素的民宿")
    for word in ("素食", "蔬食", "吃素", "全素", "純素", "素菜", "素料理", "素齋", "蛋奶素", "奶蛋素"):
        assert hybrid_search.wants_vegetarian(f"高雄{word}"), word

    class FakeBM25:
        def get_scores(self, _tokens):
            return [2.0, 1.0]

    index = {"bm25": FakeBM25(), "ids": ["bbq", "veg"], "metadatas": [{}, {}],
             "texts": ["石板烤肉與有機蔬菜", "中式料理、素食飲食"]}
    monkeypatch.setattr(hybrid_search.bm25_util, "load", lambda: index)
    monkeypatch.setattr(hybrid_search.bm25_util, "tokenize", lambda q: [q])
    assert hybrid_search._bm25_search("x", 5, None, None, True) == ["veg"]

    seen = []

    class FakeCollection:
        def query(self, **kwargs):
            seen.append(kwargs["where_document"])
            return {"ids": [[]]}

    monkeypatch.setattr(hybrid_search, "_get_collection", FakeCollection)
    hybrid_search._vector_search("x", 5, None, None, True)
    hybrid_search._vector_search("x", 5, None, None)
    assert {"$contains": "素食"} in seen[0]["$or"]
    assert seen[1] is None


if __name__ == "__main__":
    test_rrf_fuse_prefers_doc_ranked_high_in_both()
    test_rrf_fuse_exact_scores_no_ties()
    test_rrf_fuse_doc_missing_from_one_ranking_still_included()
    test_rrf_fuse_empty_rankings_returns_empty()
    test_detect_cities_single_match()
    test_detect_cities_ambiguous_bare_name_returns_both()
    test_detect_cities_exact_full_name_not_widened()
    test_detect_cities_no_match_returns_none()
    test_detect_cities_handles_tai_variant_character()
    test_detect_cities_known_alias()
    test_detect_cities_multi_city_query()
    test_detect_types_single()
    test_detect_types_multiple_is_union()
    test_detect_types_unclear_returns_none()
    test_detect_types_no_false_hit_on_substrings()
    print("ok")
