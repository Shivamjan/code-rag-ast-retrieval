## Results

_Evaluated on CodeSearchNet (Python split)_

### Chunking strategy comparison

| Strategy | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Naive + Dense | 0.740 | 0.770 | 0.755 |
| AST + Dense | 0.915 | 0.985 | 0.947 |

### Retrieval strategy comparison

| Strategy | Recall@1 | Recall@5 | MRR | Latency |
|---|---|---|---|---|
| AST + Dense | 0.915 | 0.985 | 0.947 | 63ms |
| AST + BM25 | 0.945 | 0.980 | 0.960 | 2ms |
| AST + Hybrid | 0.925 | 0.985 | 0.952 | 59ms |
| AST + Hybrid + Rerank | 0.940 | 0.985 | 0.960 | 840ms |

### Failure analysis

Cases where naive chunking fails but AST+rerank succeeds:

**Query:** `self, str->None
        
        Keyword arguments:
        self: self
        v`  
- Naive top-1: `csn/0.py:0:BokeCC.download_by_id`  
- AST top-1: `csn/0.py:0:download_by_id`  
- Ground truth: `csn/0.py:0:download_by_id`

**Query:** `Format text with color or other effects into ANSI escaped string.`  
- Naive top-1: `csn/1.py:100:sprint`  
- AST top-1: `csn/1.py:1000:sprint`  
- Ground truth: `csn/1.py:1000:sprint`

**Query:** `try:
        # normal Vimeo video
        html = get_content('https://vimeo.com/`  
- Naive top-1: `csn/2.py:200:vimeo_download_by_id_part0`  
- AST top-1: `csn/2.py:2000:vimeo_download_by_id`  
- Ground truth: `csn/2.py:2000:vimeo_download_by_id`
