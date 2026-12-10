"""
06_controlled_ablations.py
==========================
Controlled, resumable ablation study for the offline Wikipedia hybrid RAG (notebook 05).

HOW TO RUN (inside the SAME kernel where notebook 05 has already executed its setup cells,
i.e. `retriever`, `reranker`, `generator`, `answer_question`, `expand_article_leads`,
`RERANK_CANDIDATES`, `RERANK_DIR`, `ROOT` and `QUESTION_BANK` exist):

    exec(open('06_controlled_ablations.py').read())
    qs = load_questions('docs/hybrid_rag/rag_test_questions_500.json', n=500, seed=42)   # in-domain diagnostics
    run_ablation(qs, 'results/ablation_indomain')
    qs = load_questions('data/nq_open_validation.jsonl', n=500, seed=42)                 # held-out, independent
    run_ablation(qs, 'results/ablation_nq_heldout')

Every condition for a question shares ONE frozen candidate pool, so differences are caused by the
single component that changes, not by retrieval noise. Nothing here invents numbers: every figure in
summary.md is computed from the rows this script writes.

Conditions (K = 3 unless stated):
  closed_book             no retrieval (Flan-T5 alone)                       -> value of retrieval
  vector_only             dense top-K, no rerank                              -> dense baseline
  bm25_only               BM25 top-K, no rerank                               -> lexical baseline
  hybrid_no_rerank        RRF top-K, no rerank                                -> value of hybrid vs single branch
  hybrid_chunk_rerank     RRF pool + leads, cross-encoder on whole chunks     -> value of reranking
  hybrid_focused_nolead   RRF pool, sentence-window rerank, NO article leads  -> isolates lead expansion
  full_k1 / full_k3 / full_k5   full system, K sweep                          -> context-size trade-off
  full_gfe_k3             full system + generate_from_evidence                -> answer-fusion ablation
Reference condition for paired tests: full_k3.
"""
import csv, hashlib, json, math, random, re, time, unicodedata
from collections import Counter
from pathlib import Path

REFERENCE = 'full_k3'
CONDITIONS = ['closed_book', 'vector_only', 'bm25_only', 'hybrid_no_rerank', 'hybrid_chunk_rerank',
              'hybrid_focused_nolead', 'full_k1', 'full_k3', 'full_k5', 'full_gfe_k3']


# ----------------------------------------------------------------------------- text metrics
def _norm(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', str(text).casefold()) if not unicodedata.combining(c))
    return ' '.join(re.findall(r'\w+', text))


def exact_f1(answer, refs):
    a = _norm(answer).split(); em = f1 = 0.0
    for r in refs:
        b = _norm(r).split()
        em = max(em, float(a == b))
        common = sum((Counter(a) & Counter(b)).values())
        if common:
            f1 = max(f1, 2 * common / (len(a) + len(b)))
    return em, f1


def contains_alias(text, refs):
    t = ' ' + _norm(text) + ' '
    return any(r and (' ' + _norm(r) + ' ') in t for r in refs)


# ----------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def paired_bootstrap(a, b, iters=10000, seed=0):
    """Mean(b-a) with 95% percentile CI. a,b: equal-length 0/1 or real lists, paired by question."""
    rng = random.Random(seed); n = len(a); d = [y - x for x, y in zip(a, b)]
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, means[int(.025 * iters)], means[int(.975 * iters) - 1]


def mcnemar_exact(a, b):
    """Two-sided exact McNemar on paired binary outcomes (a=baseline, b=variant)."""
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p), n01, n10


def percentile(v, p):
    v = sorted(v)
    if not v:
        return float('nan')
    x = (len(v) - 1) * p / 100; lo = int(x); hi = math.ceil(x)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)


# ----------------------------------------------------------------------------- data
def load_questions(path, n=500, seed=42, id_prefix=None):
    """Load a JSON list or JSONL. Accepts keys: question; answers|answer|expected (list or str);
    optional passage_id/article_id/group. Deterministic sample; records a SHA-256 so the set is frozen."""
    p = Path(path); raw = p.read_bytes()
    text = raw.decode('utf-8')
    rows = json.loads(text) if text.lstrip().startswith('[') else [json.loads(l) for l in text.splitlines() if l.strip()]
    out = []
    for i, r in enumerate(rows):
        ans = r.get('answers') or r.get('answer') or r.get('expected') or []
        ans = [ans] if isinstance(ans, str) else list(ans)
        if not r.get('question') or not ans:
            continue          # questions without a reference answer cannot be scored for answer metrics
        out.append(dict(id=str(r.get('id', f'{id_prefix or p.stem}-{i}')), question=r['question'], answers=ans,
                        passage_id=r.get('passage_id'), article_id=r.get('article_id'),
                        group=r.get('group') or r.get('domain') or 'all'))
    rng = random.Random(seed); rng.shuffle(out)
    out = out[:n]
    print(f'Loaded {len(out)} scorable questions from {p.name}; file sha256={hashlib.sha256(raw).hexdigest()[:16]}; seed={seed}')
    return out


# ----------------------------------------------------------------------------- one question
def _safe(fn):
    try:
        return fn(), None
    except Exception as exc:                       # BM25 timeout etc. is recorded, never hidden
        return [], repr(exc)


def _score(q, cond, hits_for_rank, result, retr_ms, errors, warnings):
    ev = result['visible_evidence']
    em, f1 = exact_f1(result['answer'], q['answers'])
    abstained = bool(result['abstained'])
    row = dict(id=q['id'], group=q['group'], condition=cond, answer=result['answer'], abstained=abstained,
               em=em, f1=f1, alias=float((not abstained) and contains_alias(result['answer'], q['answers'])),
               evidence_has_answer=float(contains_alias(' '.join(e['text'] for e in ev), q['answers'])) if ev else 0.0,
               n_evidence=len(ev), gen_calls=result['generation_calls'],
               gen_ms=result['latency_seconds'] * 1000, retrieval_ms=retr_ms,
               warnings=warnings, errors=errors,
               evidence_text=' || '.join(f"{e['title']}: {e['text']}" for e in ev),
               evidence_ids=[e['passage_id'] for e in ev])
    if q.get('passage_id'):
        ids = [h['passage_id'] for h in hits_for_rank]
        rank = ids.index(q['passage_id']) + 1 if q['passage_id'] in ids else None
        row.update(gold_hit=float(rank is not None), mrr=1 / rank if rank else 0.0,
                   ndcg=1 / math.log2(rank + 1) if rank else 0.0)
    if q.get('article_id'):
        row['article_hit'] = float(any(h['article_id'] == q['article_id'] for h in hits_for_rank))
    return row


def run_question(q, K=3, chunk_reranker=None):
    g = generator
    question = q['question']; rows = []
    # ---- ONE frozen candidate pool per question (shared by every condition) ----
    vec, ev_ = _safe(lambda: retriever.search(question, 5, use_cache=False, mode='vector')); t_vec = retriever.last_timings.get('total_ms', 0)
    bm, eb_ = _safe(lambda: retriever.search(question, 5, use_cache=False, mode='bm25')); t_bm = retriever.last_timings.get('total_ms', 0)
    hyb, eh_ = _safe(lambda: retriever.search(question, 5, use_cache=False, mode='hybrid'))
    t_hyb = retriever.last_timings.get('total_ms', 0); warn = list(retriever.last_warnings)
    pool, ep_ = _safe(lambda: retriever.search(question, RERANK_CANDIDATES, use_cache=False, mode='hybrid', candidate_pool=True))
    t_pool = retriever.last_timings.get('total_ms', 0); warn_pool = list(retriever.last_warnings)
    leads = expand_article_leads(retriever, pool) if pool else []
    foc5 = reranker.rank(question, leads, 5, use_cache=False); t_foc = reranker.last_ms
    foc_nolead5 = reranker.rank(question, pool, 5, use_cache=False)
    chunk5 = chunk_reranker.rank(question, leads, 5, use_cache=False) if chunk_reranker else []
    t_chunk = chunk_reranker.last_ms if chunk_reranker else 0

    plan = {
        'closed_book':          ([], 'closed_book', 0, [], []),
        'vector_only':          (vec[:K], 'concatenate', t_vec, [ev_], []),
        'bm25_only':            (bm[:K], 'concatenate', t_bm, [eb_], []),
        'hybrid_no_rerank':     (hyb[:K], 'concatenate', t_hyb, [eh_], warn),
        'hybrid_chunk_rerank':  (chunk5[:K], 'concatenate', t_pool + t_chunk, [ep_], warn_pool),
        'hybrid_focused_nolead': (foc_nolead5[:K], 'concatenate', t_pool + t_foc, [ep_], warn_pool),
        'full_k1':              (foc5[:1], 'concatenate', t_pool + t_foc, [ep_], warn_pool),
        'full_k3':              (foc5[:3], 'concatenate', t_pool + t_foc, [ep_], warn_pool),
        'full_k5':              (foc5[:5], 'concatenate', t_pool + t_foc, [ep_], warn_pool),
        'full_gfe_k3':          (foc5[:3], 'generate_from_evidence', t_pool + t_foc, [ep_], warn_pool),
    }
    for cond, (hits, method, retr_ms, errs, warnings) in plan.items():
        result = answer_question(g, question, hits, method)
        rows.append(_score(q, cond, hits, result, retr_ms, [e for e in errs if e], warnings))
    return rows


# ----------------------------------------------------------------------------- runner (resumable)
def run_ablation(questions, out_dir, K=3, use_chunk_reranker=True):
    out = ROOT / out_dir if not Path(out_dir).is_absolute() else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = out / 'rows.jsonl'
    done = set()
    if store.exists():
        done = {json.loads(l)['id'] for l in store.open() if l.strip()}
    chunk_rr = EvidenceReranker(RERANK_DIR) if use_chunk_reranker else None
    (out / 'questions.json').write_text(json.dumps([dict(id=q['id'], question=q['question']) for q in questions]))
    (out / 'manifest.json').write_text(json.dumps(dict(
        n_questions=len(questions), K=K, conditions=CONDITIONS, reference=REFERENCE,
        question_ids_sha256=hashlib.sha256('|'.join(q['id'] for q in questions).encode()).hexdigest(),
        candidates=getattr(retriever, 'candidates', None), ef_search=getattr(retriever, 'ef_search', None),
        rerank_candidates=RERANK_CANDIDATES, started=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    t0 = time.time(); todo = [q for q in questions if q['id'] not in done]
    print(f'{len(done)} already done, {len(todo)} to run -> {store}')
    with store.open('a') as fh:
        for i, q in enumerate(todo, 1):
            rows = run_question(q, K, chunk_rr)
            fh.write(json.dumps(dict(id=q['id'], rows=rows)) + '\n'); fh.flush()
            if i % 10 == 0:
                print(f'  {i}/{len(todo)}  elapsed {time.time()-t0:.0f}s  eta {(time.time()-t0)/i*(len(todo)-i):.0f}s')
    return summarize(out)


# ----------------------------------------------------------------------------- analysis
def _load_rows(out):
    rows = []
    for l in (Path(out) / 'rows.jsonl').open():
        if l.strip():
            rows += json.loads(l)['rows']
    return rows


def summarize(out):
    out = Path(out); rows = _load_rows(out)
    by = {c: {r['id']: r for r in rows if r['condition'] == c} for c in CONDITIONS}
    ids = sorted(set.intersection(*[set(v) for v in by.values() if v])) if by[REFERENCE] else []
    lines = [f'# Ablation summary  (n = {len(ids)} questions; paired design; reference = {REFERENCE})', '',
             'Alias = normalised gold string appears in the answer. Evid. = gold string appears in the evidence the generator SAW. '
             'CI = 95% Wilson. Gold-hit/MRR only where a labelled gold passage exists. Not semantic correctness.', '',
             '| Condition | EM | F1 | Alias [95% CI] | Evid. has answer | Gold hit@K | MRR@K | Abstain | p50 / p95 ms (retr+gen) |',
             '|---|---|---|---|---|---|---|---|---|']
    csv_rows = []
    for c in CONDITIONS:
        rs = [by[c][i] for i in ids if i in by[c]]
        if not rs:
            continue
        n = len(rs); k = sum(r['alias'] for r in rs); lo, hi = wilson(int(k), n)
        gold = [r for r in rs if 'gold_hit' in r]
        tot = [r['retrieval_ms'] + r['gen_ms'] for r in rs]
        line = dict(condition=c, n=n, em=sum(r['em'] for r in rs) / n, f1=sum(r['f1'] for r in rs) / n,
                    alias=k / n, alias_lo=lo, alias_hi=hi, evid=sum(r['evidence_has_answer'] for r in rs) / n,
                    gold_hit=(sum(r['gold_hit'] for r in gold) / len(gold)) if gold else None,
                    mrr=(sum(r['mrr'] for r in gold) / len(gold)) if gold else None,
                    abstain=sum(r['abstained'] for r in rs) / n, p50=percentile(tot, 50), p95=percentile(tot, 95))
        csv_rows.append(line)
        f = lambda x: 'n/a' if x is None else f'{x:.3f}'
        lines.append(f"| {c} | {line['em']:.3f} | {line['f1']:.3f} | {line['alias']:.3f} [{lo:.3f}, {hi:.3f}] | "
                     f"{line['evid']:.3f} | {f(line['gold_hit'])} | {f(line['mrr'])} | {line['abstain']:.3f} | "
                     f"{line['p50']:.0f} / {line['p95']:.0f} |")
    lines += ['', f'## Paired comparison vs {REFERENCE} (alias metric)', '',
              '| Condition | Δ alias (cond − ref) [95% bootstrap CI] | McNemar p | only-cond-right | only-ref-right |', '|---|---|---|---|---|']
    ref = [by[REFERENCE][i]['alias'] for i in ids]
    for c in CONDITIONS:
        if c == REFERENCE or not by[c]:
            continue
        a = [by[c][i]['alias'] for i in ids]
        d, lo, hi = paired_bootstrap(ref, a); p, n01, n10 = mcnemar_exact(ref, a)
        lines.append(f'| {c} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {n01} | {n10} |')
    lines += ['', 'Reading guide: a difference counts as supported only if its CI excludes 0 AND McNemar p < 0.05. '
              'Report non-significant results honestly — "no measurable benefit at this sample size" is a valid finding.']
    (out / 'summary.md').write_text('\n'.join(lines)); print('\n'.join(lines))
    with (out / 'summary.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0])); w.writeheader(); w.writerows(csv_rows)
    return csv_rows


def failure_taxonomy(out, condition=REFERENCE):
    """Classify every wrong answer: retrieval miss / evidence-selection miss / generation miss.
    Needs gold strings only (works for NQ-style data). Pool-level check is approximated by the
    shared-pool conditions: if hybrid_no_rerank evidence lacked the answer AND full evidence lacked it -> retrieval."""
    rows = _load_rows(out)
    full = {r['id']: r for r in rows if r['condition'] == condition}
    base = {r['id']: r for r in rows if r['condition'] == 'hybrid_no_rerank'}
    cnt = Counter()
    for i, r in full.items():
        if r['alias']:
            cnt['correct'] += 1
        elif r['abstained']:
            cnt['abstained'] += 1
        elif r['evidence_has_answer']:
            cnt['generation_failure (answer was in evidence)'] += 1
        elif base.get(i, {}).get('evidence_has_answer'):
            cnt['selection_failure (plain RRF had it, final selection lost it)'] += 1
        else:
            cnt['retrieval_failure (no variant surfaced the answer)'] += 1
    total = sum(cnt.values())
    for k, v in cnt.most_common():
        print(f'{k:62s} {v:4d}  {v/total:6.1%}')
    return cnt


# ----------------------------------------------------------------------------- human review
def export_review_sheet(out, n=100, seed=7, condition=REFERENCE, reviewers=('A', 'B')):
    """Blind sheet: reviewers see question, answer and the evidence the generator saw — NOT the gold answer."""
    rows = [r for r in _load_rows(out) if r['condition'] == condition]
    random.Random(seed).shuffle(rows); rows = rows[:n]
    cols = ['id', 'question', 'answer', 'evidence_text', 'claims_total', 'claims_supported',
            'correctness_0_0.5_1', 'answer_relevance_0_0.5_1', 'reviewer', 'notes']
    qtext = {}
    for p in [Path(out) / 'questions.json']:
        if p.exists():
            qtext = {q['id']: q['question'] for q in json.loads(p.read_text())}
    for rv in reviewers:
        path = Path(out) / f'review_sheet_{rv}.csv'
        with path.open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
            for r in rows:
                w.writerow(dict(id=r['id'], question=qtext.get(r['id'], ''), answer=r['answer'],
                                evidence_text=r['evidence_text'], reviewer=rv))
        print('wrote', path)


def score_reviews(*paths):
    """Faithfulness = supported claims / all claims (micro-average). Correctness mean. Cohen's kappa between 2 reviewers."""
    data = []
    for p in paths:
        with open(p, newline='', encoding='utf-8') as fh:
            data.append({r['id']: r for r in csv.DictReader(fh) if r['claims_total'] not in ('', None)})
    for d, p in zip(data, paths):
        if not d:
            print(f'{Path(p).name}: no completed rows yet'); continue
        ct = sum(float(r['claims_total']) for r in d.values()); cs = sum(float(r['claims_supported']) for r in d.values())
        cor = [float(r['correctness_0_0.5_1']) for r in d.values()]
        lo, hi = wilson(int(cs), int(ct))
        print(f'{Path(p).name}: n={len(d)}  faithfulness={cs/ct:.3f} [{lo:.3f},{hi:.3f}]  correctness={sum(cor)/len(cor):.3f}')
    if len(data) == 2 and data[0] and data[1]:
        common = sorted(set(data[0]) & set(data[1]))
        a = [data[0][i]['correctness_0_0.5_1'] for i in common]; b = [data[1][i]['correctness_0_0.5_1'] for i in common]
        po = sum(x == y for x, y in zip(a, b)) / len(common)
        ca, cb = Counter(a), Counter(b)
        pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / len(common) ** 2
        print(f'Inter-annotator agreement on correctness: {po:.3f} raw, Cohen kappa = {(po-pe)/(1-pe) if pe < 1 else 1:.3f}  (n={len(common)})')
