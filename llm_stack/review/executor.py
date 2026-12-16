"""Parallel multi-lens and work-stealing chunk execution engines with straggler rescue and offload failover."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import threading
import time

from ..core import RequestCancelled, http_post_json
from .discovery import REVIEW_LENSES, _rev_attr


def _post_json_cancellable(url, payload, timeout, cancel_event=None):
    """Call http_post_json, passing cancel_event when supported by the callable (mock-safe)."""
    post_fn = _rev_attr("http_post_json", http_post_json)
    if cancel_event is not None:
        try:
            params = inspect.signature(post_fn).parameters
            if "cancel_event" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return post_fn(url, payload, timeout=timeout, cancel_event=cancel_event)
        except (TypeError, ValueError):
            pass
    return post_fn(url, payload, timeout=timeout)


def run_one_chunk(rurl, rev, lens_title, sys_prompt, chunk_text, args, chunk_label="", chunk_idx=0, cancel_event=None):
    time_mod = _rev_attr("time", time)
    t0 = time_mod.time()
    opts = {"temperature": 0.15}
    if args.max_tokens is not None:
        opts["num_predict"] = args.max_tokens
    payload = {
        "model": rev["target"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Review the following code:\n\n{chunk_text}"},
        ],
        "options": opts,
        "stream": False,
    }
    if not args.think:
        payload["think"] = False
    body, backend, model = _post_json_cancellable(
        f"{rurl}/api/chat", payload, timeout=600.0 if args.deep else 240.0, cancel_event=cancel_event
    )
    wall = time_mod.time() - t0
    eval_c = body.get("eval_count", 0)
    eval_ns = body.get("eval_duration", 0)
    tps = (eval_c / (eval_ns / 1e9)) if eval_ns else 0.0
    msg = body.get("message", {})
    content = (msg.get("content") or "").strip()
    if not content:
        if (msg.get("thinking") or "").strip():
            raise RuntimeError("model spent all tokens in thinking mode with empty final content (increase --max-tokens or omit --think)")
        raise RuntimeError("empty response from backend (possible GPU/OOM crash; check Ollama logs)")
    return {
        "node": rev["node"], "target": rev["target"], "ctx": rev.get("ctx", 8192),
        "backend": backend, "model": model, "lens": lens_title,
        "chunk_idx": chunk_idx, "chunk_label": chunk_label,
        "content": content, "tokens": eval_c, "tps": tps, "wall": wall,
    }


def execute_single_chunk_lenses(rurl, reviewers, standby_parent_revs, single_chunk, make_prompt_fn, args):
    n = len(reviewers)
    results, failed_nodes, tasks = [], set(), []
    for idx, rev in enumerate(reviewers):
        lens_title, lens_desc = (
            ("Full audit", "critical bugs, security, edge cases, architecture, and maintainability")
            if n == 1
            else REVIEW_LENSES[idx % len(REVIEW_LENSES)]
        )
        tasks.append((rev, lens_title, make_prompt_fn(lens_title, lens_desc)))
        print(f"  - {rev['node']:10s} | {rev['target']:16s} ({rev['model']}, ctx={rev['ctx']}) -> {lens_title}")
    print("\nRunning reviews in parallel...", flush=True)

    global_cancel = threading.Event()
    failed_lenses = []
    pool = ThreadPoolExecutor(max_workers=n)
    interrupted = False
    try:
        fut_map = {
            pool.submit(run_one_chunk, rurl, rev, lt, sp, single_chunk["text"], args, single_chunk["label"], idx, global_cancel): (rev, lt, sp, idx)
            for idx, (rev, lt, sp) in enumerate(tasks)
        }
        for fut in as_completed(fut_map):
            rev, lt, sp, idx = fut_map[fut]
            try:
                res = fut.result()
                results.append(res)
                print(f"  [OK] {res['node']:10s} ({res['target']}) | {res['lens']} | {res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)", flush=True)
            except RequestCancelled:
                pass
            except Exception as exc:
                failed_nodes.add(rev["node"])
                failed_lenses.append((lt, sp, idx))
                print(f"  [ERR] {rev['node']} ({rev['target']}): {exc}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        global_cancel.set()
        raise
    finally:
        global_cancel.set()
        pool.shutdown(wait=not interrupted, cancel_futures=interrupted)

    if failed_lenses:
        fallback_rev = None
        if results:
            best_ok = max(results, key=lambda r: r["tps"])
            fallback_rev = next((r for r in reviewers if r["target"] == best_ok["target"]), None)
        elif standby_parent_revs:
            fallback_rev = standby_parent_revs[0]
            print(f"  [failover] Child reviewer(s) failed in offload mode; falling back to parent '{fallback_rev['node']}'...", flush=True)
        if fallback_rev is not None:
            for lt, sp, idx in failed_lenses:
                try:
                    res = run_one_chunk(rurl, fallback_rev, lt, sp, single_chunk["text"], args, single_chunk["label"], idx)
                    results.append(res)
                    print(f"  [OK] {res['node']:10s} ({res['target']}) | {res['lens']} [failover] | {res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)", flush=True)
                except Exception as exc:
                    print(f"  [ERR] Failover {fallback_rev['node']} ({lt}): {exc}", flush=True)
    results.sort(key=lambda r: r["chunk_idx"])
    return results, failed_nodes


def execute_work_stealing_chunks(rurl, reviewers, standby_parent_revs, chunks, sys_prompt, args):
    time_mod = _rev_attr("time", time)
    n = len(reviewers)
    failed_nodes = set()
    for rev in reviewers:
        print(f"  - {rev['node']:10s} | {rev['target']:16s} ({rev['model']}, ctx={rev['ctx']}) [worker]")
    print(f"\nDispatching {len(chunks)} chunks across {n} node(s) (dynamic work-stealing)...", flush=True)

    pending = [{"idx": idx, "chunk": ch, "attempts": 0, "avoid_workers": set()} for idx, ch in enumerate(chunks)]
    in_flight, results_by_idx, completed_walls, completed_by_worker = {}, {}, [], {}
    cond = threading.Condition()
    worker_seq = [0]
    active_worker_ids = set()
    active_threads, total_workers, standby_activated, stop_flag = [n], [n], [False], [False]
    total_chunks = len(chunks)
    hedge_min = 30.0 if args.deep else 12.0
    hedge_max = 90.0 if args.deep else 45.0
    threads = []

    def _next_worker_id(rev):
        wid = f"w{worker_seq[0]}:{rev['node']}:{rev['target']}"
        worker_seq[0] += 1
        return wid

    def _cancel_all_in_flight():
        for infl in in_flight.values():
            for ev in infl.get("cancels", {}).values():
                ev.set()

    def _worker(rev, wid):
        my_node = rev["node"]
        decremented, consecutive_errs = False, 0
        try:
            while True:
                job, rescued_from, my_cancel = None, None, None
                with cond:
                    while True:
                        if stop_flag[0] or len(results_by_idx) >= total_chunks:
                            stop_flag[0] = True
                            _cancel_all_in_flight()
                            return
                        pick_pos, pos = None, 0
                        while pos < len(pending):
                            cand = pending[pos]
                            if cand["idx"] in results_by_idx:
                                pending.pop(pos)
                                continue
                            if wid not in cand["avoid_workers"]:
                                pick_pos = pos
                                break
                            pos += 1
                        if pick_pos is not None:
                            job = pending.pop(pick_pos)
                            my_cancel = threading.Event()
                            in_flight[job["idx"]] = {
                                "job": job, "node": my_node, "started": time_mod.monotonic(),
                                "hedged": False, "active_workers": {wid}, "cancels": {wid: my_cancel},
                            }
                            break
                        if not in_flight:
                            if not pending:
                                return
                            any_eligible = any(
                                any(aw not in p["avoid_workers"] for aw in active_worker_ids)
                                for p in pending
                            )
                            if not any_eligible:
                                return
                        if not pending and completed_by_worker.get(wid, 0) > 0 and in_flight:
                            now = time_mod.monotonic()
                            sorted_walls = sorted(completed_walls)
                            median_wall = sorted_walls[len(sorted_walls) // 2] if sorted_walls else 5.0
                            hedge_after = max(hedge_min, min(hedge_max, median_wall * 4.0))
                            oldest_idx, oldest_elapsed = None, 0.0
                            for c_idx, info in in_flight.items():
                                if not info["hedged"] and wid not in info["active_workers"] and c_idx not in results_by_idx and wid not in info["job"]["avoid_workers"]:
                                    elapsed = now - info["started"]
                                    if elapsed >= hedge_after and elapsed > oldest_elapsed:
                                        oldest_elapsed, oldest_idx = elapsed, c_idx
                            if oldest_idx is not None:
                                info = in_flight[oldest_idx]
                                info["hedged"] = True
                                my_cancel = threading.Event()
                                info["active_workers"].add(wid)
                                info["cancels"][wid] = my_cancel
                                job, rescued_from = info["job"], info["node"]
                                break
                        cond.wait(timeout=1.0)

                ch = job["chunk"]
                try:
                    res = run_one_chunk(rurl, rev, ch["label"], sys_prompt, ch["text"], args, ch["label"], job["idx"], cancel_event=my_cancel)
                    consecutive_errs, first_to_finish, done_n = 0, False, 0
                    with cond:
                        if job["idx"] not in results_by_idx:
                            first_to_finish = True
                            results_by_idx[job["idx"]] = res
                            infl = in_flight.pop(job["idx"], None)
                            if infl:
                                for ev in infl.get("cancels", {}).values():
                                    if ev is not my_cancel:
                                        ev.set()
                            completed_walls.append(res["wall"])
                            completed_by_worker[wid] = completed_by_worker.get(wid, 0) + 1
                            done_n = len(results_by_idx)
                            if done_n >= total_chunks:
                                stop_flag[0] = True
                                _cancel_all_in_flight()
                            cond.notify_all()
                    if first_to_finish:
                        tag = f" [rescued from {rescued_from}]" if rescued_from else ""
                        print(f"  [{done_n}/{total_chunks}] [OK] {res['node']:10s} ({res['target']}) | {ch['label']}{tag} | {res['tokens']} tok @ {res['tps']:.1f} tok/s ({res['wall']:.1f}s)", flush=True)
                except Exception as exc:
                    requeued, stale, retire_worker, spawn_standby = False, False, False, []
                    with cond:
                        if isinstance(exc, RequestCancelled) or (my_cancel is not None and my_cancel.is_set()) or job["idx"] in results_by_idx or stop_flag[0]:
                            stale = True
                            infl = in_flight.get(job["idx"])
                            if infl:
                                infl["active_workers"].discard(wid)
                                infl["cancels"].pop(wid, None)
                                if not infl["active_workers"]:
                                    in_flight.pop(job["idx"], None)
                        else:
                            consecutive_errs += 1
                            job["avoid_workers"].add(wid)
                            infl = in_flight.get(job["idx"])
                            still_active_elsewhere = False
                            if infl:
                                infl["active_workers"].discard(wid)
                                infl["cancels"].pop(wid, None)
                                if infl["active_workers"]:
                                    infl["hedged"] = len(infl["active_workers"]) > 1
                                    still_active_elsewhere = True
                                else:
                                    in_flight.pop(job["idx"], None)
                            failed_nodes.add(my_node)
                            if active_threads[0] <= 1 and standby_parent_revs and not standby_activated[0]:
                                standby_activated[0] = True
                                for s_rev in standby_parent_revs:
                                    s_wid = _next_worker_id(s_rev)
                                    active_worker_ids.add(s_wid)
                                    spawn_standby.append((s_rev, s_wid))
                                active_threads[0] += len(spawn_standby)
                                total_workers[0] += len(spawn_standby)
                            if not still_active_elsewhere and len(job["avoid_workers"]) < total_workers[0] and active_threads[0] > 1:
                                job["attempts"] += 1
                                pending.append(job)
                                requeued = True
                            if active_threads[0] > 1 or consecutive_errs >= 2:
                                active_threads[0] = max(0, active_threads[0] - 1)
                                active_worker_ids.discard(wid)
                                decremented = True
                                retire_worker = True
                            cond.notify_all()
                    if spawn_standby:
                        new_threads = []
                        for s_rev, s_wid in spawn_standby:
                            print(f"  [failover] Child workers failed in offload mode; activating parent '{s_rev['node']}' ({s_rev['target']})...", flush=True)
                            new_threads.append(threading.Thread(target=_worker, args=(s_rev, s_wid), daemon=True))
                        with cond:
                            threads.extend(new_threads)
                        for st_thread in new_threads:
                            st_thread.start()
                    if not stale:
                        suffix = " -> re-queued to another node" if requeued else ""
                        retire_tag = " [worker retired]" if retire_worker else ""
                        print(f"  [ERR] {my_node:10s} ({rev['target']}) | {ch['label']}: {exc}{suffix}{retire_tag}", flush=True)
                    if retire_worker:
                        return
        finally:
            with cond:
                active_worker_ids.discard(wid)
                if not decremented:
                    active_threads[0] = max(0, active_threads[0] - 1)
                cond.notify_all()

    initial_threads = []
    for rev in reviewers:
        wid = _next_worker_id(rev)
        active_worker_ids.add(wid)
        initial_threads.append(threading.Thread(target=_worker, args=(rev, wid), daemon=True))
    with cond:
        threads.extend(initial_threads)
    for t in initial_threads:
        t.start()
    try:
        with cond:
            while len(results_by_idx) < total_chunks and active_threads[0] > 0:
                cond.wait(timeout=0.5)
            stop_flag[0] = True
            _cancel_all_in_flight()
            cond.notify_all()
    except KeyboardInterrupt:
        with cond:
            stop_flag[0] = True
            _cancel_all_in_flight()
            cond.notify_all()
        raise

    join_deadline = time_mod.monotonic() + 0.5
    for t in list(threads):
        rem = join_deadline - time_mod.monotonic()
        if rem <= 0:
            break
        t.join(timeout=rem)

    results = [results_by_idx[i] for i in sorted(results_by_idx)]
    if 0 < len(results) < total_chunks:
        print(f"\n[WARN] Incomplete review: {len(results)}/{total_chunks} chunk(s) completed ({total_chunks - len(results)} failed).", flush=True)
    return results, failed_nodes
