/* Driver, parallel level-synchronous BFS, trace reconstruction and CLI IPC
 * for tlx standalone C executables. Included at the end of model.c. */

#ifndef TLX_STANDALONE_MAIN_H
#define TLX_STANDALONE_MAIN_H

static void tlx_expand_block(tlx_worker *w, const tlx_block *b) {
  w->cur_states = b->words;
  w->cur_logs = b->logs;
  uint32_t n = b->len;
  tlx_global *g = w->g;
  uint32_t done_parents = 0;

  for (uint32_t si = 0; si < n; si++) {
    if (__builtin_expect(__atomic_load_n(&g->stop, __ATOMIC_RELAXED), 0)) {
      w->cur_block_left += n - si;
      break;
    }
    if (__builtin_expect(g->train_states > 0 && w->generated >= g->train_states, 0)) {
      tlx_record_outcome(g, TLX_ST_TRAIN_DONE, 0, 0, TLX_NO_PARENT);
      w->cur_block_left += n - si;
      break;
    }
    if (__builtin_expect(g->train_ms > 0 && (si & 63u) == 0, 0)) {
      uint64_t ms = (tlx_now_ns() - g->start_ns) / 1000000ULL;
      if (ms >= g->train_ms) {
        tlx_record_outcome(g, TLX_ST_TRAIN_DONE, 0, 0, TLX_NO_PARENT);
        w->cur_block_left += n - si;
        break;
      }
    }
    w->cur_si = si;
    w->cur_parent_log = b->logs[si];
    w->cur_parent_gen = 0;
    w->parent_new[si] = 0;

    const uint64_t *s0 = TLX_WORDS > 0 ? (b->words + (size_t)si * TLX_WORDS) : NULL;
    int rc = tlx_expand_one(w, s0);
    if (__builtin_expect(rc < 0, 0)) {
      tlx_record_outcome(g, rc == TLX_MISS ? TLX_ST_MISS : TLX_ST_FALLBACK, 0, 0, TLX_NO_PARENT);
      w->cur_block_left += n - si;
      w->local_status = -1;
      for (uint32_t k = 0; k < done_parents; k++) {
        uint32_t deg = w->parent_new[k];
        w->outdegree[deg < 31 ? deg : 31]++;
      }
      return;
    }
    if (__builtin_expect(w->local_status != 0, 0)) {
      uint32_t vp = w->viol_parent_idx <= si ? w->viol_parent_idx : si;
      w->cur_block_left += n - (vp + 1);
      for (uint32_t k = 0; k < done_parents; k++) {
        uint32_t deg = w->parent_new[k];
        w->outdegree[deg < 31 ? deg : 31]++;
      }
      return;
    }
    if (__builtin_expect(w->cur_parent_gen == 0, 0)) {
      if (g->check_deadlock) {
        if (!tlx_ring_drain(w)) {
          uint32_t vp = w->viol_parent_idx <= si ? w->viol_parent_idx : si;
          w->cur_block_left += n - (vp + 1);
          for (uint32_t k = 0; k < done_parents; k++) {
            uint32_t deg = w->parent_new[k];
            w->outdegree[deg < 31 ? deg : 31]++;
          }
          return;
        }
        tlx_record_outcome(g, TLX_ST_DEADLOCK, 0, 0, w->cur_parent_log);
        w->cur_block_left += n - (si + 1);
        w->local_status = -1;
        for (uint32_t k = 0; k <= si; k++) {
          uint32_t deg = w->parent_new[k];
          w->outdegree[deg < 31 ? deg : 31]++;
        }
        return;
      }
    }
    done_parents = si + 1;
  }
  int ok = tlx_ring_drain(w);
  if (!ok && w->local_status != 0 && w->viol_parent_idx < n) {
    w->cur_block_left += n - (w->viol_parent_idx + 1);
  }
  uint32_t upto = ok ? done_parents : (w->viol_parent_idx < done_parents ? w->viol_parent_idx : done_parents);
  for (uint32_t k = 0; k < upto; k++) {
    uint32_t deg = w->parent_new[k];
    w->outdegree[deg < 31 ? deg : 31]++;
  }
  tlx_stat_add(&w->level_expanded, done_parents);
}

static void tlx_worker_expand_level(tlx_worker *w, int parallel) {
  tlx_global *g = w->g;
  uint32_t nlists = g->n_workers;
  uint32_t me = w->me;
  w->cur_depth = g->cur_depth;

  for (uint32_t k = 0; k < nlists; k++) {
    tlx_block_list *list = &g->cur_lists[(me + k) % nlists];
    for (;;) {
      if (__builtin_expect(__atomic_load_n(&g->stop, __ATOMIC_RELAXED), 0)) return;
      if (__builtin_expect(__atomic_load_n(&g->grow_req, __ATOMIC_RELAXED), 0)) {
        tlx_sp_park(g);
        if (__atomic_load_n(&g->stop, __ATOMIC_RELAXED)) return;
      }
      size_t idx = parallel ? __atomic_fetch_add(&list->cursor, 1, __ATOMIC_RELAXED) : list->cursor++;
      if (idx >= list->len) break;
      tlx_expand_block(w, &list->items[idx]);
      if (w->local_status != 0) return;
    }
  }
  if (!tlx_worker_flush_out(w)) {
    tlx_record_outcome(g, TLX_ST_FALLBACK, 0, 0, TLX_NO_PARENT);
    w->local_status = -1;
  }
}

static void tlx_level_install(tlx_global *g) {
  if (__atomic_load_n(&g->stop, __ATOMIC_ACQUIRE)) {
    /* Preserve cur_lists and next_count so final `left` stats stay accurate. */
    __atomic_store_n(&g->all_done, 1, __ATOMIC_RELEASE);
    return;
  }
  /* Recycle old current-level slabs into each worker's free list */
  for (uint32_t i = 0; i < g->n_workers; i++) {
    tlx_slab_push_free(&g->workers[i].free_slabs, g->cur_lists[i].slabs);
    g->cur_lists[i].slabs = NULL;
    g->cur_lists[i].len = 0;
    g->cur_lists[i].cursor = 0;
  }
  /* Swap each worker's next_list into cur_lists */
  uint64_t total_next = 0;
  for (uint32_t i = 0; i < g->n_workers; i++) {
    tlx_worker *w = &g->workers[i];
    if (w->fp_stripe > 0) {
      __atomic_fetch_add(&g->fp_count, w->fp_stripe, __ATOMIC_RELAXED);
      w->fp_stripe = 0;
    }
    tlx_block_list tmp = g->cur_lists[i];
    g->cur_lists[i] = w->next_list;
    g->cur_lists[i].cursor = 0;
    w->next_list = tmp;
    w->next_list.len = 0;
    w->next_list.cursor = 0;
    w->next_list.slabs = NULL;
    total_next += w->next_count;
    __atomic_store_n(&w->next_count, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&w->level_expanded, 0, __ATOMIC_RELAXED);
  }
  g->cur_depth++;
  __atomic_store_n(&g->cur_level_states, total_next, __ATOMIC_RELAXED);
  if (total_next == 0) {
    __atomic_store_n(&g->all_done, 1, __ATOMIC_RELEASE);
  } else {
    g->solo_level = (g->n_workers > 1 && total_next < (uint64_t)g->n_workers * 64ULL) ? 1 : 0;
    g->active_workers = g->solo_level ? 1 : g->n_workers;
  }
}

static void *tlx_worker_thread(void *arg) {
  tlx_worker *w = (tlx_worker *)arg;
  tlx_global *g = w->g;
  pthread_mutex_lock(&g->bar_mu);
  while (!g->workers_ready) {
    pthread_cond_wait(&g->bar_cv, &g->bar_mu);
  }
  pthread_mutex_unlock(&g->bar_mu);
  for (;;) {
    if (__atomic_load_n(&g->all_done, __ATOMIC_ACQUIRE)) break;
    if (!g->solo_level) {
      tlx_worker_expand_level(w, 1);
      tlx_sp_leave(g);
    } else if (w->me == 0) {
      tlx_worker_expand_level(w, 0);
      tlx_sp_leave(g);
    }
    /* Level barrier */
    pthread_mutex_lock(&g->bar_mu);
    uint64_t gen = g->bar_gen;
    g->bar_arrived++;
    if (g->bar_arrived == g->n_workers) {
      g->bar_arrived = 0;
      tlx_level_install(g);
      g->bar_gen = gen + 1;
      pthread_cond_broadcast(&g->bar_cv);
    } else {
      while (g->bar_gen == gen) {
        pthread_cond_wait(&g->bar_cv, &g->bar_mu);
      }
    }
    pthread_mutex_unlock(&g->bar_mu);
  }
  return NULL;
}

static void *tlx_progress_thread(void *arg) {
  tlx_global *g = (tlx_global *)arg;
  uint64_t wait_ms = g->progress_first_ms;
  while (!__atomic_load_n(&g->stop, __ATOMIC_RELAXED) && !__atomic_load_n(&g->all_done, __ATOMIC_RELAXED)) {
    uint64_t slept = 0;
    while (slept < wait_ms && !__atomic_load_n(&g->stop, __ATOMIC_RELAXED) && !__atomic_load_n(&g->all_done, __ATOMIC_RELAXED)) {
      uint64_t step = wait_ms - slept;
      if (step > 100) step = 100;
      struct timespec ts;
      ts.tv_sec = (time_t)(step / 1000);
      ts.tv_nsec = (long)((step % 1000) * 1000000ULL);
      nanosleep(&ts, NULL);
      slept += step;
    }
    if (__atomic_load_n(&g->stop, __ATOMIC_RELAXED) || __atomic_load_n(&g->all_done, __ATOMIC_RELAXED)) break;
    uint64_t gen = g->init_generated, dist = g->init_distinct, q = 0, expanded = 0;
    uint32_t md = 1;
    for (uint32_t i = 0; i < g->n_workers; i++) {
      gen += __atomic_load_n(&g->workers[i].generated, __ATOMIC_RELAXED);
      dist += __atomic_load_n(&g->workers[i].distinct_added, __ATOMIC_RELAXED);
      q += __atomic_load_n(&g->workers[i].next_count, __ATOMIC_RELAXED);
      expanded += __atomic_load_n(&g->workers[i].level_expanded, __ATOMIC_RELAXED);
      uint32_t d = __atomic_load_n(&g->workers[i].max_depth, __ATOMIC_RELAXED);
      if (d > md) md = d;
    }
    uint64_t cur_lvl = __atomic_load_n(&g->cur_level_states, __ATOMIC_RELAXED);
    if (cur_lvl > expanded) q += cur_lvl - expanded;
    fprintf(stdout, "P %" PRIu64 " %" PRIu64 " %" PRIu64 " %u\n", gen, dist, q, md);
    fflush(stdout);
    wait_ms = g->progress_every_ms > 0 ? g->progress_every_ms : 60000;
  }
  return NULL;
}

static int tlx_run_init(tlx_global *g) {
  int saved_st = g->single_threaded;
  g->single_threaded = 1;
  g->active_workers = 1;
  tlx_worker *w = &g->workers[0];
  int rc = init_fn(w);
  if (rc != TLX_OK) {
    tlx_record_outcome(g, rc == TLX_MISS ? TLX_ST_MISS : TLX_ST_FALLBACK, 1, 0, TLX_NO_PARENT);
    goto init_fail;
  }
  for (size_t i = 0; i < w->init_len; i++) {
    const uint64_t *s1 = TLX_WORDS > 0 ? (w->init_buf + i * TLX_WORDS) : w->init_buf;
    g->init_generated++;
    int in_model = 1;
#if TLX_N_CONSTRAINTS > 0
    int cr = tlx_check_constraints(s1);
    if (cr < 0) {
      tlx_record_outcome(g, TLX_ST_FALLBACK, 1, 0, TLX_NO_PARENT);
      goto init_fail;
    }
    in_model = cr;
#endif
    uint64_t key = (TLX_DIRECT_BITSET_BITS > 0 && g->table.kind == TLX_FP_BITSET) ? s1[0] : tlx_state_fp(s1);
    uint64_t real_fp = (TLX_DIRECT_BITSET_BITS > 0 && g->table.kind == TLX_FP_BITSET) ? tlx_state_fp(s1) : key;
    int is_new = 1;
    if (in_model) {
      int ins = tlx_fp_insert(w, key, 1, 1);
      if (ins < 0) {
        goto init_fail;
      }
      if (g->grow_req) {
        tlx_sp_park(g);
        if (__atomic_load_n(&g->stop, __ATOMIC_RELAXED)) goto init_fail;
      }
      is_new = ins;
    } else {
#if TLX_PURE_INVS && !TLX_HAS_SYMMETRY
      if (real_fp != 0 && w->checked_outside &&
          w->checked_outside[real_fp & (TLX_CHECKED_OUTSIDE_SLOTS - 1u)] == real_fp) {
        is_new = 0;
      }
#endif
    }
    if (is_new) {
      uint64_t lr = tlx_tracelog_push(&w->log, &g->alloc_bytes, g->maxmem, g->can_spill, 0, TLX_NO_PARENT, real_fp);
      if (lr == TLX_LOG_ERR) {
        tlx_record_outcome(g, TLX_ST_FALLBACK, 1, 0, TLX_NO_PARENT);
        goto init_fail;
      }
      if (in_model) {
        g->init_distinct++;
        if (1u > w->max_depth) w->max_depth = 1u;
        if (!tlx_worker_push_next(w, s1, lr)) {
          tlx_record_outcome(g, TLX_ST_FALLBACK, 1, 0, TLX_NO_PARENT);
          goto init_fail;
        }
      }
#if TLX_N_INVS > 0
      uint32_t vidx = 0;
      int ir = tlx_check_invs(s1, &vidx);
      if (ir != 1) {
        if (ir == 0) {
          tlx_record_outcome(g, TLX_ST_INV_VIOLATED, 1, vidx, lr);
        } else {
          tlx_record_outcome(g, TLX_ST_FALLBACK, 1, 0, TLX_NO_PARENT);
        }
        goto init_fail;
      }
#endif
      if (!in_model) {
#if TLX_PURE_INVS && !TLX_HAS_SYMMETRY
        if (real_fp != 0) {
          if (!w->checked_outside) w->checked_outside = (uint64_t *)calloc(TLX_CHECKED_OUTSIDE_SLOTS, sizeof(uint64_t));
          if (w->checked_outside) w->checked_outside[real_fp & (TLX_CHECKED_OUTSIDE_SLOTS - 1u)] = real_fp;
        }
#endif
      }
    }
  }
  if (w->init_buf) {
    size_t ibytes = w->init_cap * (size_t)TLX_WORD_STORAGE * sizeof(uint64_t);
    free(w->init_buf);
    __atomic_fetch_sub(&g->alloc_bytes, ibytes, __ATOMIC_RELAXED);
    w->init_buf = NULL;
    w->init_len = 0;
    w->init_cap = 0;
  }
  w->distinct_added = 0;
  if (!tlx_worker_flush_out(w)) {
    tlx_record_outcome(g, TLX_ST_FALLBACK, 1, 0, TLX_NO_PARENT);
    g->single_threaded = saved_st;
    return 0;
  }
  g->single_threaded = saved_st;
  g->cur_depth = 0;
  tlx_level_install(g);
  return 1;

init_fail:
  w->distinct_added = 0;
  g->single_threaded = saved_st;
  return 0;
}

static void tlx_emit_trace_fps(tlx_global *g, uint64_t log_ref) {
  if (log_ref == TLX_NO_PARENT || log_ref == TLX_LOG_ERR) {
    fprintf(stdout, "T ERR\n");
    return;
  }
  size_t cap = 64, len = 0;
  uint64_t *fps = (uint64_t *)malloc(cap * sizeof(uint64_t));
  if (!fps) { fprintf(stdout, "T ERR\n"); return; }
  uint64_t cur = log_ref;
  while (cur != TLX_NO_PARENT) {
    uint32_t wid = (uint32_t)(cur >> 48);
    size_t idx = (size_t)(cur & ((1ULL << 48) - 1ULL));
    if (cur == TLX_LOG_ERR || wid >= g->n_workers || idx >= g->workers[wid].log.len) {
      free(fps);
      fprintf(stdout, "T ERR\n");
      return;
    }
    tlx_log_entry e = g->workers[wid].log.chunks[idx >> TLX_TRACE_CHUNK_SHIFT][idx & TLX_TRACE_CHUNK_MASK];
    if (len == cap) {
      if (cap > SIZE_MAX / (2u * sizeof(uint64_t))) {
        free(fps);
        fprintf(stdout, "T ERR\n");
        return;
      }
      cap *= 2;
      uint64_t *nf = (uint64_t *)realloc(fps, cap * sizeof(uint64_t));
      if (!nf) {
        free(fps);
        fprintf(stdout, "T ERR\n");
        return;
      }
      fps = nf;
    }
    fps[len++] = e.fp;
    cur = e.parent;
  }
  fprintf(stdout, "T %zu", len);
  for (size_t i = len; i > 0; i--) {
    fprintf(stdout, " %" PRIu64, fps[i - 1]);
  }
  fputc('\n', stdout);
  free(fps);
}

int main(int argc, char **argv) {
  tlx_global g;
  memset(&g, 0, sizeof(g));
  g.n_workers = 1;
  g.check_deadlock = 1;
  g.fp_limit = 1ULL << 30;
  g.maxmem = SIZE_MAX;
  size_t fp_init = 1ULL << 20;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) {
      long v = atol(argv[++i]);
      g.n_workers = (uint32_t)(v < 1 ? 1 : (v > 256 ? 256 : v));
    } else if (strcmp(argv[i], "--deadlock") == 0 && i + 1 < argc) {
      g.check_deadlock = atoi(argv[++i]) != 0;
    } else if (strcmp(argv[i], "--fp-init") == 0 && i + 1 < argc) {
      fp_init = (size_t)strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--fp-limit") == 0 && i + 1 < argc) {
      g.fp_limit = (size_t)strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--fp-fixed") == 0 && i + 1 < argc) {
      g.fp_fixed = atoi(argv[++i]) != 0;
    } else if (strcmp(argv[i], "--can-spill") == 0 && i + 1 < argc) {
      g.can_spill = atoi(argv[++i]) != 0;
    } else if (strcmp(argv[i], "--maxmem") == 0 && i + 1 < argc) {
      g.maxmem = (size_t)strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--train-states") == 0 && i + 1 < argc) {
      g.train_states = strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--train-ms") == 0 && i + 1 < argc) {
      g.train_ms = strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--progress-first-ms") == 0 && i + 1 < argc) {
      g.progress_first_ms = strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--progress-every-ms") == 0 && i + 1 < argc) {
      g.progress_every_ms = strtoull(argv[++i], NULL, 10);
    }
  }

  g.single_threaded = (g.n_workers == 1);
  g.start_ns = tlx_now_ns();
  pthread_mutex_init(&g.sp_mu, NULL);
  pthread_cond_init(&g.sp_cv, NULL);
  pthread_mutex_init(&g.outcome_mu, NULL);
  pthread_mutex_init(&g.bar_mu, NULL);
  pthread_cond_init(&g.bar_cv, NULL);

  int use_bitset = 0;
#if TLX_DIRECT_BITSET_BITS > 0
  if (!g.fp_fixed) {
    size_t bbytes = (size_t)1ULL << (TLX_DIRECT_BITSET_BITS > 3 ? (TLX_DIRECT_BITSET_BITS - 3) : 0);
    if (bbytes <= g.maxmem / 4) use_bitset = 1;
  }
#endif
  if (!tlx_table_init(&g.table, fp_init, use_bitset, g.maxmem, g.can_spill, &g.alloc_bytes, 0)) {
    fprintf(stdout, "R %d 0 0 0 0 0 0 0 0 0\n", TLX_ST_FALLBACK);
    fflush(stdout);
    goto destroy_sync;
  }

  g.workers = (tlx_worker *)calloc(g.n_workers, sizeof(tlx_worker));
  g.cur_lists = (tlx_block_list *)calloc(g.n_workers, sizeof(tlx_block_list));
  if (!g.workers || !g.cur_lists) {
    free(g.workers);
    free(g.cur_lists);
    tlx_table_free(&g.table, &g.alloc_bytes);
    fprintf(stdout, "R %d 0 0 0 0 0 0 0 0 0\n", TLX_ST_FALLBACK);
    fflush(stdout);
    goto destroy_sync;
  }
  for (uint32_t i = 0; i < g.n_workers; i++) {
    g.workers[i].g = &g;
    g.workers[i].me = i;
    tlx_list_init(&g.workers[i].next_list);
    tlx_tracelog_init(&g.workers[i].log);
    tlx_list_init(&g.cur_lists[i]);
#if TLX_N_APROPS == 0
    if (g.table.kind != TLX_FP_BITSET) {
      size_t sc_bytes = (size_t)TLX_SEEN_CAP * sizeof(uint64_t);
      if (sc_bytes * (size_t)g.n_workers <= g.maxmem / 8 &&
          tlx_mem_reserve(&g.alloc_bytes, g.maxmem, g.can_spill, sc_bytes)) {
        g.workers[i].seen_cache = (uint64_t *)calloc(TLX_SEEN_CAP, sizeof(uint64_t));
        if (!g.workers[i].seen_cache) {
          __atomic_fetch_sub(&g.alloc_bytes, sc_bytes, __ATOMIC_RELAXED);
        }
      }
    }
#endif
  }

  if (tlx_run_init(&g)) {
    if (g.progress_first_ms > 0) {
      fprintf(stdout, "I %" PRIu64 " %" PRIu64 "\n", g.init_generated, g.init_distinct);
      fflush(stdout);
    }
    if (!g.all_done) {
      pthread_t prog_thr;
      int prog_started = 0;
      if (g.progress_first_ms > 0) {
        if (pthread_create(&prog_thr, NULL, tlx_progress_thread, &g) == 0) {
          prog_started = 1;
        }
      }
      if (g.single_threaded) {
        while (!g.all_done) {
          tlx_worker_expand_level(&g.workers[0], 0);
          tlx_level_install(&g);
        }
      } else {
        pthread_t *thrs = (pthread_t *)malloc(g.n_workers * sizeof(pthread_t));
        if (!thrs) {
          tlx_record_outcome(&g, TLX_ST_FALLBACK, 0, 0, TLX_NO_PARENT);
        } else {
          g.workers_ready = 0;
          uint32_t spawned = 1;
          for (uint32_t i = 1; i < g.n_workers; i++) {
            if (pthread_create(&thrs[i], NULL, tlx_worker_thread, &g.workers[i]) != 0) {
              break;
            }
            spawned++;
          }
          pthread_mutex_lock(&g.bar_mu);
          if (spawned < g.n_workers) {
            tlx_record_outcome(&g, TLX_ST_FALLBACK, 0, 0, TLX_NO_PARENT);
            __atomic_store_n(&g.all_done, 1, __ATOMIC_RELEASE);
          }
          g.workers_ready = 1;
          pthread_cond_broadcast(&g.bar_cv);
          pthread_mutex_unlock(&g.bar_mu);
          if (spawned == g.n_workers) {
            tlx_worker_thread(&g.workers[0]);
          }
          for (uint32_t i = 1; i < spawned; i++) {
            pthread_join(thrs[i], NULL);
          }
          free(thrs);
        }
      }
      if (prog_started) {
        __atomic_store_n(&g.all_done, 1, __ATOMIC_RELEASE);
        pthread_join(prog_thr, NULL);
      }
    }
  }

  uint64_t total_gen = g.init_generated;
  uint64_t total_dist = g.init_distinct;
  uint32_t max_depth = g.init_generated > 0 ? 1 : 0;
  uint64_t outdeg[32];
  memset(outdeg, 0, sizeof(outdeg));
  uint64_t left = 0;

  for (uint32_t i = 0; i < g.n_workers; i++) {
    tlx_worker *w = &g.workers[i];
    total_gen += w->generated;
    total_dist += w->distinct_added;
    if (w->max_depth > max_depth) max_depth = w->max_depth;
    for (int b = 0; b < 32; b++) outdeg[b] += w->outdegree[b];
    if (g.status != TLX_ST_OK) {
      left += w->next_count + w->cur_block_left;
      for (size_t bi = g.cur_lists[i].cursor; bi < g.cur_lists[i].len; bi++) {
        left += g.cur_lists[i].items[bi].len;
      }
    }
  }

  if (g.status == TLX_ST_TRAIN_DONE) {
    /* Clean exit for PGO profile flush */
    goto cleanup;
  }

  fprintf(stdout, "R %d %d %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %u %" PRIu64 " %u %" PRIu64 "\n",
          g.status, g.in_init, g.init_generated, g.init_distinct, total_gen, total_dist,
          max_depth, left, g.viol_idx, g.fp_full_entries);
  fprintf(stdout, "O");
  for (int b = 0; b < 32; b++) fprintf(stdout, " %" PRIu64, outdeg[b]);
  fputc('\n', stdout);
  if (g.status == TLX_ST_INV_VIOLATED || g.status == TLX_ST_APROP_VIOLATED || g.status == TLX_ST_DEADLOCK) {
    tlx_emit_trace_fps(&g, g.viol_log);
  }
  fflush(stdout);

cleanup:
  for (uint32_t i = 0; i < g.n_workers; i++) {
    tlx_slab_free_all(g.cur_lists[i].slabs);
    free(g.cur_lists[i].items);
    tlx_slab_free_all(g.workers[i].next_list.slabs);
    free(g.workers[i].next_list.items);
    tlx_slab_free_all(g.workers[i].free_slabs);
    tlx_tracelog_free(&g.workers[i].log);
    free(g.workers[i].seen_cache);
    free(g.workers[i].checked_outside);
    free(g.workers[i].init_buf);
  }
  free(g.workers);
  free(g.cur_lists);
  tlx_table_free(&g.table, &g.alloc_bytes);
destroy_sync:
  pthread_mutex_destroy(&g.sp_mu);
  pthread_cond_destroy(&g.sp_cv);
  pthread_mutex_destroy(&g.outcome_mu);
  pthread_mutex_destroy(&g.bar_mu);
  pthread_cond_destroy(&g.bar_cv);
  return 0;
}

#endif
