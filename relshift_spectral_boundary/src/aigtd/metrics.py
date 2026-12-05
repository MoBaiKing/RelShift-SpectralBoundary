"""Sentence and document metrics, using only the Python standard library.

Undefined precision/recall/F1 are 0. Empty corpus/documents are rejected.
A transition event is indexed by (document index, right sentence index).
"""


def _ratio(a, b):
    return a / b if b else 0.0


def _prf(tp, fp, fn):
    return _ratio(tp, tp+fp), _ratio(tp, tp+fn), _ratio(2*tp, 2*tp+fp+fn)


def compute_metrics(y_true_docs, y_pred_docs):
    if not isinstance(y_true_docs, list) or not isinstance(y_pred_docs, list):
        raise ValueError('Expected list[list[int]]')
    if not y_true_docs or len(y_true_docs) != len(y_pred_docs):
        raise ValueError('Nonempty corpus and matching document counts required')
    tn = fp = fn = tp = exact = single = btp = bfp = bfn = 0
    for true, pred in zip(y_true_docs, y_pred_docs):
        if not isinstance(true, list) or not isinstance(pred, list) or not true or len(true) != len(pred):
            raise ValueError('Nonempty documents and matching sentence counts required')
        if any(type(y) is not int or y not in (0, 1) for y in true+pred):
            raise ValueError('Labels must be integers 0 or 1 (bool excluded)')
        exact += true == pred
        single += len(set(pred)) == 1
        for a, b in zip(true, pred):
            tn += a == b == 0
            fp += a == 0 and b == 1
            fn += a == 1 and b == 0
            tp += a == b == 1
        for i in range(1, len(true)):
            a, b = true[i] != true[i-1], pred[i] != pred[i-1]
            btp += a and b
            bfp += not a and b
            bfn += a and not b
    p, r, f = _prf(tp, fp, fn)
    ph, rh, fh = _prf(tn, fn, fp)
    bp, br, bf = _prf(btp, bfp, bfn)
    n, nd = tn+fp+fn+tp, len(y_true_docs)
    accuracy = (tn+tp)/n
    values = dict(accuracy=accuracy, precision=p, precision_human=ph,
                  macro_precision=(p+ph)/2, recall=r, recall_human=rh,
                  macro_recall=(r+rh)/2, f1_machine=f, f1_human=fh,
                  macro_f1=(f+fh)/2, micro_f1=accuracy,
                  doc_exact_match=exact/nd, transition_precision=bp,
                  transition_recall=br, transition_f1=bf,
                  single_class_pred_docs_ratio=single/nd)
    return dict(tn_hh=tn, fp_hm=fp, fn_mh=fn, tp_mm=tp,
                total_sents=n, total_docs=nd,
                single_class_pred_docs=single,
                transition_tp=btp, transition_fp=bfp, transition_fn=bfn,
                **values, round4={k: format(v, '.4f') for k, v in values.items()})
