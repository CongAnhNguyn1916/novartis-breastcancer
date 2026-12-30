import numpy as np


def harrell_c_index(event_times, event_observed, risk_scores) -> float:
    times = np.asarray(event_times, dtype=float)
    events = np.asarray(event_observed, dtype=int)
    scores = np.asarray(risk_scores, dtype=float)

    if not (len(times) == len(events) == len(scores)):
        raise ValueError("event_times, event_observed, and risk_scores must share length")
    if len(times) < 2:
        raise ValueError("at least 2 observations are required to compute C-index")
    if not (
        np.all(np.isfinite(times))
        and np.all(np.isfinite(scores))
    ):
        raise ValueError("event_times and risk_scores must be finite")

    concordant = 0.0
    comparable = 0.0
    n = len(times)

    for i in range(n):
        if events[i] != 1:
            continue
        t_i = times[i]
        s_i = scores[i]
        later = times > t_i
        if np.any(later):
            s_later = scores[later]
            comparable += float(s_later.size)
            concordant += float(np.sum(s_i > s_later))
            concordant += 0.5 * float(np.sum(s_i == s_later))

        tied_time = (times == t_i) & (events == 0)
        if np.any(tied_time):
            s_tied = scores[tied_time]
            comparable += float(s_tied.size)
            concordant += float(np.sum(s_i > s_tied))
            concordant += 0.5 * float(np.sum(s_i == s_tied))

    if comparable == 0.0:
        raise ValueError("no comparable pairs available to compute C-index")
    return float(concordant / comparable)
