# Results (task 6.1)

Measured with `scripts/bench_app.py` on a copy of the real database (1 GB; 1,556 persons, 22,899 faces, 13,341 images), Windows 10, offscreen Qt, warm thumbnail cache, nothing else running. "Before" is the integrated code (`main` + #201–#204) before this change.

| Operation | Before | After | Budget |
|---|---|---|---|
| Start-up to window shown | 41.4 s (26–41 s) | **4.5 s** | 6 s |
| Post-start-up UI work in the first 4 s | — (inside start-up) | 1.3 s, longest stall 0.37 s | stall < 0.5 s |
| Persons tab, first show | 6.0 s | **0.40 s** | 0.5 s |
| Objects tab, first show | 0.4 s (cost was in start-up: 14 s) | **0.13 s** | 0.5 s |
| Other tabs | ≤ 0.4 s | ≤ 0.07 s | 0.5 s |
| `refresh_persons` (UI-thread time) | 0.56 s | **0.10 s** | 0.2 s |
| Delete 400 persons | 46 s | **0.05 s** | 0.5 s |
| Recognition profile build (`build_profiles`) | 2.3 s | 0.82 s | — |
| Rescan of an image folder (`--jobs`) | 1.6–2.2 s (8.5 s on a 13k-file folder) | **0.43 s** (2.2 s) | — |
| Recognition incumbents load (`--jobs`) | 2.2–3.8 s | **0.70 s** | — |

Start-up phases now (from `app.perf`): imports ≈ 3 s, `init_db` 0.2 s, `build_ui` 0.47 s, image-browser refresh (opens the first image, builds the de-oldified pairing index) 1.2 s.

## What made the difference

- 7 missing foreign-key indexes (`auto_assignments.previous_person_id` / `corrected_person_id` above all) + a guard test.
- Objects / Locations / Persons panels load on first show; `sklearn` imported only when clustering runs (−4.9 s of imports).
- Shared thumbnail cache (memory + disk, scaled `QImageReader` decode), used by the sidebar, Persons table, Objects table/gallery, Tree Studio list and family-tree photos; no decoding or `stat()` per person on the UI thread.
- Persons table: id → item maps instead of O(n²) row scans, column-only `list_persons`, no per-cell flags (edit delegate), viewport-lazy thumbnails.
- Sidebar: persons reload coalesced and run on a worker; in-place widget diff instead of re-laying out 1,555 widgets; visible rows computed from the scroll position (the old geometry check loaded every thumbnail); first fill created in batches with one layout pass.

## Task 2.3 (bulk data access)

- **Scan:** one column-only preload of known images replaces a full `Image` row lookup per file. New `images.file_hash` / `images.relative_path` indexes stop the full table scan per new file (re-attach by relative path, re-link of moved files by hash).
- **Recognition:** the incumbents index and the correction-veto map read plain columns instead of `Face` entities with selectin-loaded blobs. Results were verified identical (15,433 faces).
- **Profile build and wrong-dimension cleanup:** column-only / bulk `UPDATE` (previous commit).
- **Detection:** commits every 25 images or 2 s instead of after every image. A passive WAL checkpoint runs after detection and embedding.
- **Verification:** the `--jobs` benchmark measures wall time including row fetching. `app.perf`'s `SLOW SQL` hook times only statement execution, so it shows no warnings for these loads in a quiet run, before or after. The logged warnings came from contended pipeline runs.

## Not done / follow-ups

- `Face.blob` stays `lazy="selectin"`. Paths that need embeddings (deep-recognition candidates, clustering) still load full `Face` entities. Converting them means reworking the 2,000-line recognition service. On this DB the entity load costs ~2 s vs ~0.4 s as columns.
- Image-browser start-up (1.2 s): the first image and the de-oldified pairing index are still built on the UI thread at start-up.
- The sidebar still creates one widget per person (≈1.3 s of UI work spread over the first seconds). A virtualised list view would remove it.
