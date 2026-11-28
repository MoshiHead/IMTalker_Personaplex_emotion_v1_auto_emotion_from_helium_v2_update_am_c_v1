"""integrate_helium_emotion.py — idempotent exact-anchor patcher for the live server.

Usage (on the live machine, from the IMTalker dir):
    python integrate_helium_emotion.py <server_file.py>

Two profiles are auto-detected:
  * SER profile  — server already carries the auto_emotion integration
    (user-voice SER; the default live flow: the streaming notebook's
    emotion-injection step runs FIRST, then this patcher).
  * PLAIN profile — plain AH server without SER.

Every patch is an exact (anchor -> replacement) string substitution; each
anchor must occur EXACTLY once or the patcher aborts WITHOUT touching the
file. All insertions are marked HELIUM_EMOTION_PATCH_V2, a
<file>.bak_helium backup is written, and the patched file is compile-checked.
Patching twice is a no-op; upgrading from HELIUM_EMOTION_PATCH_V1 restores the
backup and re-patches.

What gets wired (SER profile; PLAIN omits `select` — no emotion seam):
  import   guarded `import helium_emotion as _hemo`
  args     --helium_emotion / --helium_head_path / --helium_head_device /
           --helium_temperature / --helium_ema_alpha / --helium_enter_margin /
           --helium_min_dwell_s / --helium_gate_rms / --helium_gru_reset_silence_s
  init     manager created whenever --helium_emotion is set (INDEPENDENT of
           --auto_emotion; anchored on the CALL `init_auto_emotion_manager(args)`,
           never on the fallback stub `def`)
  feed     per-80ms-step head update inside the direct_reply_hidden producer
           (hidden [1,4096], reply_codes [1,8,1], reply_pcm [1920], live mimi)
  select   helium prediction wins over the SER emotion id
  reset    manager reset per browser session
  fm       generator/FM.py (next to the server): the happy CFG boost follows
           the emotion blend instead of jumping at a switch
           (HELIUM_FM_BOOST_BLEND_V1; own marker, applied even when the server
           already carries V2; skipped with a note if the anchor is absent)

Run with: --helium_emotion --helium_head_path helium_emotion_head_final.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

MARKER = "HELIUM_EMOTION_PATCH_V2"
LEGACY_MARKERS = ("HELIUM_EMOTION_PATCH_V1",)

# ---------------------------------------------------------------------------
# Inserted blocks (indentation matches their anchors exactly)
# ---------------------------------------------------------------------------
ARGPARSE_BLOCK = (
    "        # HELIUM_EMOTION_PATCH_V2 (agent emotion from Helium hidden states)\n"
    '        parser.add_argument("--helium_emotion", action="store_true",\n'
    '                            help="Agent-emotion head from Helium hidden states (replaces user-voice SER)")\n'
    '        parser.add_argument("--helium_head_path", default="helium_emotion_head_final.pt")\n'
    '        parser.add_argument("--helium_head_device", default="cuda")\n'
    '        parser.add_argument("--helium_temperature", type=float, default=1.0)\n'
    '        parser.add_argument("--helium_ema_alpha", type=float, default=-1.0,\n'
    '                            help="-1 = use config.json next to the head (training grid-search)")\n'
    '        parser.add_argument("--helium_enter_margin", type=float, default=-1.0)\n'
    '        parser.add_argument("--helium_min_dwell_s", type=float, default=-1.0)\n'
    '        parser.add_argument("--helium_gate_rms", type=float, default=0.006,\n'
    '                            help="smoother only advances while reply RMS >= this (assistant speaking)")\n'
    '        parser.add_argument("--helium_gru_reset_silence_s", type=float, default=3.0,\n'
    '                            help="reset GRU context after this much assistant silence; <=0 disables")\n'
)

INIT_BLOCK = (
    "    # HELIUM_EMOTION_PATCH_V2: agent-emotion head (independent of --auto_emotion)\n"
    '    if bool(getattr(args, "helium_emotion", False)):\n'
    "        if _hemo is not None:\n"
    "            _hemo.init_helium_emotion_manager(args)\n"
    "        else:\n"
    '            print("[HELIUM-EMOTION] disabled: helium_emotion.py not deployed", flush=True)\n'
)

FEED_ANCHOR = "                            pending_reply_hidden.append(hidden.squeeze(0).contiguous())\n"
FEED_BLOCK = (
    "                            _hem = _hemo.get_helium_emotion_manager() if _hemo is not None else None\n"
    "                            if _hem is not None:\n"
    "                                _hem.feed_step(hidden, ev.get(\"reply_codes\"), reply_pcm,\n"
    "                                               mimi=getattr(reply_engine, \"mimi\", None))\n"
)

SELECT_BLOCK = (
    "        _hem = _hemo.get_helium_emotion_manager() if _hemo is not None else None\n"
    "        if _hem is not None:\n"
    "            _emotion_id = _hem.current_emotion_id(default=_emotion_id)\n"
)

RESET_BLOCK = (
    "        _hem = _hemo.get_helium_emotion_manager() if _hemo is not None else None\n"
    "        if _hem is not None:\n"
    "            _hem.reset_session()\n"
)

# ---------------------------------------------------------------------------
# Anchors (exact strings from the live server / the SER-patched server)
# ---------------------------------------------------------------------------
SER_IMPORT_ANCHOR = "    from auto_emotion import get_auto_emotion_manager, init_auto_emotion_manager\n"
SER_IMPORT_BLOCK = (
    "    # HELIUM_EMOTION_PATCH_V2\n"
    "    try:\n"
    "        import helium_emotion as _hemo\n"
    "    except Exception:\n"
    "        _hemo = None\n"
)
PLAIN_IMPORT_ANCHOR = "from renderer.models import IMTRenderer\n"
PLAIN_IMPORT_BLOCK = (
    "# HELIUM_EMOTION_PATCH_V2\n"
    "try:\n"
    "    import helium_emotion as _hemo\n"
    "except Exception:\n"
    "    _hemo = None\n"
)

SER_ARGPARSE_ANCHOR = (
    '        parser.add_argument("--auto_emotion", action="store_true",\n'
    '                            help="Detect the user\'s emotion from their voice each utterance '
    'and drive the avatar\'s expression automatically (--emotion_id becomes the '
    'initial/fallback emotion)")\n'
)
PLAIN_ARGPARSE_ANCHOR = (
    '        parser.add_argument("--direct_reply_hidden", action="store_true", default=True, '
    'help="Use Moshi generation hidden directly instead of re-encoding reply audio")\n'
)

SER_INIT_ANCHOR = (
    '    if bool(getattr(args, "auto_emotion", False)):\n'
    "        init_auto_emotion_manager(args)\n"
)
PLAIN_INIT_ANCHOR = (
    "        fm_engine = get_engine()\n"
    "        fm_engine.reset_session()\n"
)
PLAIN_INIT_BLOCK = (
    "        # HELIUM_EMOTION_PATCH_V2: agent-emotion head (created once per process)\n"
    '        if bool(getattr(args, "helium_emotion", False)) and _hemo is not None \\\n'
    "                and _hemo.get_helium_emotion_manager() is None:\n"
    "            _hemo.init_helium_emotion_manager(args)\n"
)

SER_SELECT_ANCHOR = (
    "        _auto_emotion_mgr = get_auto_emotion_manager()\n"
    "        if _auto_emotion_mgr is not None:\n"
    "            _emotion_id = _auto_emotion_mgr.current_emotion_id(default=_emotion_id)\n"
)

SER_RESET_ANCHOR = (
    "        _auto_emotion_mgr = get_auto_emotion_manager()\n"
    "        if _auto_emotion_mgr is not None:\n"
    "            _auto_emotion_mgr.reset_session()\n"
)
PLAIN_RESET_ANCHOR = (
    "        reply_engine = get_moshi_engine() if args.enable_moshi_reply else None\n"
    "        if reply_engine is not None:\n"
    "            reply_engine.reset_session()\n"
)


def _ser_patches():
    return [
        ("import", SER_IMPORT_ANCHOR, SER_IMPORT_ANCHOR + SER_IMPORT_BLOCK),
        ("argparse", SER_ARGPARSE_ANCHOR, SER_ARGPARSE_ANCHOR + ARGPARSE_BLOCK),
        ("init", SER_INIT_ANCHOR, SER_INIT_ANCHOR + INIT_BLOCK),
        ("feed", FEED_ANCHOR, FEED_ANCHOR + FEED_BLOCK),
        ("select", SER_SELECT_ANCHOR, SER_SELECT_ANCHOR + SELECT_BLOCK),
        ("reset", SER_RESET_ANCHOR, SER_RESET_ANCHOR + RESET_BLOCK),
    ]


def _plain_patches():
    return [
        ("import", PLAIN_IMPORT_ANCHOR, PLAIN_IMPORT_ANCHOR + PLAIN_IMPORT_BLOCK),
        ("argparse", PLAIN_ARGPARSE_ANCHOR, PLAIN_ARGPARSE_ANCHOR + ARGPARSE_BLOCK),
        ("init", PLAIN_INIT_ANCHOR, PLAIN_INIT_ANCHOR + PLAIN_INIT_BLOCK),
        ("feed", FEED_ANCHOR, FEED_ANCHOR + FEED_BLOCK),
        ("reset", PLAIN_RESET_ANCHOR, PLAIN_RESET_ANCHOR + RESET_BLOCK),
    ]
# ---------------------------------------------------------------------------
# generator/FM.py — happy CFG boost follows the emotion blend
# (independent marker: applied even when the server already carries V2)
# ---------------------------------------------------------------------------
FM_MARKER = "HELIUM_FM_BOOST_BLEND_V1"
FM_BOOST_ANCHOR = (
    "        if _emotion_cfg_scale is not None and emotion_id is not None:\n"
    "            _eid = int(emotion_id.reshape(-1)[0].item()) if torch.is_tensor(emotion_id) else int(emotion_id)\n"
    "            if _eid == 1:  # happy\n"
    '                _emotion_cfg_scale = _emotion_cfg_scale * float(getattr(self.opt, "emotion_cfg_boost_happy", 1.0) or 1.0)\n'
)
FM_BOOST_BLOCK = (
    "        # HELIUM_FM_BOOST_BLEND_V1: the happy boost follows emotion_blend. Keyed\n"
    "        # on the TARGET id only, every mid-speech switch into/out of happy jumped\n"
    "        # the emotion guidance 1x <-> boost in a single chunk while the emotion\n"
    "        # bias was still half-blended (mouth pops / locks into a grin). Reads the\n"
    "        # raw ints the server passes, so there is no per-chunk GPU->CPU sync.\n"
    "        if _emotion_cfg_scale is not None and emotion_id is not None:\n"
    '            _boost_happy = float(getattr(self.opt, "emotion_cfg_boost_happy", 1.0) or 1.0)\n'
    "\n"
    "            def _boost_eid(v):\n"
    "                if isinstance(v, int):\n"
    "                    return v\n"
    "                return int(torch.as_tensor(v).reshape(-1)[0].item())\n"
    "\n"
    "            _boost_mult = _boost_happy if _boost_eid(_emotion_id_raw) == 1 else 1.0\n"
    "            if _emotion_id_prev_raw is not None and emotion_blend < 1.0:\n"
    "                _boost_prev = _boost_happy if _boost_eid(_emotion_id_prev_raw) == 1 else 1.0\n"
    "                _boost_mult = _boost_prev + (_boost_mult - _boost_prev) * emotion_blend\n"
    "            _emotion_cfg_scale = _emotion_cfg_scale * _boost_mult\n"
)


def patch_fm(fm_path: Path) -> int:
    """Non-fatal: returns 0 when patched / already patched / not applicable."""
    if not fm_path.exists():
        print(f"[patch-fm] {fm_path} not found; skipping the happy-boost blend fix.")
        return 0
    src = fm_path.read_text(encoding="utf-8")
    if FM_MARKER in src:
        print(f"[patch-fm] {fm_path.name} already patched ({FM_MARKER} present).")
        return 0
    n = src.count(FM_BOOST_ANCHOR)
    if n == 0:
        print(f"[patch-fm] boost anchor not in {fm_path.name} (emotion patches not applied "
              "yet, or the upstream changed) — skipping, FM unchanged.")
        return 0
    if n != 1:
        print(f"[patch-fm] ABORT — boost anchor found {n}x (expected 1); FM unchanged.")
        return 2
    new_src = src.replace(FM_BOOST_ANCHOR, FM_BOOST_BLOCK)
    for needed in ("_emotion_id_raw", "_emotion_id_prev_raw", "emotion_blend"):
        if new_src.find(needed) > new_src.find(FM_MARKER) or new_src.find(needed) < 0:
            print(f"[patch-fm] ABORT — `{needed}` is not defined before the boost; FM unchanged.")
            return 2
    try:
        compile(new_src, str(fm_path), "exec")
    except SyntaxError as exc:
        print(f"[patch-fm] ABORT — patched FM.py does not compile: {exc}")
        return 3
    backup = fm_path.with_suffix(fm_path.suffix + ".bak_helium")
    if not backup.exists():
        backup.write_text(src, encoding="utf-8")
    fm_path.write_text(new_src, encoding="utf-8")
    print(f"[patch-fm] OK — {fm_path.name}: happy CFG boost now follows emotion_blend "
          f"(backup: {backup.name})")
    return 0


# ---------------------------------------------------------------------------
# static/index_v3_binary_fullscreen_aj_nodrop.html — canvas save()/restore()
# The "no rotation" edit of drawFrameBitmap() commented out videoCtx.restore()
# but kept videoCtx.save(): the canvas state stack grew by one entry per frame
# (25/s) for the whole session.
# ---------------------------------------------------------------------------
HTML_MARKER = "HELIUM_PLAYER_RESTORE_FIX_V1"
HTML_ANCHOR = (
    "      videoCtx.drawImage(bitmap, dx, dy, dw, dh);\n"
    "\n"
    "    }\n"
)
HTML_BLOCK = (
    "      videoCtx.drawImage(bitmap, dx, dy, dw, dh);\n"
    "      // HELIUM_PLAYER_RESTORE_FIX_V1: must pair with save() above, otherwise the\n"
    "      // canvas state stack grows by one entry per frame (25/s) all session.\n"
    "      videoCtx.restore();\n"
    "    }\n"
)


def patch_html(html_path: Path) -> int:
    """Non-fatal: returns 0 when patched / already fine / not applicable."""
    if not html_path.exists():
        print(f"[patch-html] {html_path} not found; skipping the canvas restore fix.")
        return 0
    src = html_path.read_text(encoding="utf-8")
    if HTML_MARKER in src:
        print(f"[patch-html] {html_path.name} already patched ({HTML_MARKER} present).")
        return 0
    n = src.count(HTML_ANCHOR)
    if n != 1:
        print(f"[patch-html] anchor found {n}x in {html_path.name} (rotated player or "
              "already balanced) — unchanged.")
        return 0
    backup = html_path.with_suffix(html_path.suffix + ".bak_helium")
    if not backup.exists():
        backup.write_text(src, encoding="utf-8")
    html_path.write_text(src.replace(HTML_ANCHOR, HTML_BLOCK), encoding="utf-8")
    print(f"[patch-html] OK — {html_path.name}: videoCtx.restore() paired with save() "
          f"(backup: {backup.name}). Hard-refresh the browser tab (Ctrl+Shift+R).")
    return 0


def patch(server_path: Path) -> int:
    rc = patch_server(server_path)
    if rc != 0:
        return rc
    rc = patch_fm(server_path.parent / "generator" / "FM.py")
    if rc != 0:
        return rc
    return patch_html(server_path.parent / "static" / "index_v3_binary_fullscreen_aj_nodrop.html")


def patch_server(server_path: Path) -> int:
    src = server_path.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"[patch] {server_path.name} already patched ({MARKER} present); nothing to do.")
        return 0
    backup = server_path.with_suffix(server_path.suffix + ".bak_helium")
    if any(m in src for m in LEGACY_MARKERS):
        if backup.exists():
            print(f"[patch] legacy patch found; restoring {backup.name} before re-patching")
            src = backup.read_text(encoding="utf-8")
        else:
            print("[patch] ABORT — legacy HELIUM_EMOTION_PATCH_V1 present but no "
                  ".bak_helium backup to restore from; revert the file manually.")
            return 3

    ser_profile = "init_auto_emotion_manager(args)" in src
    profile = "SER" if ser_profile else "PLAIN"
    print(f"[patch] profile: {profile}")
    patches = _ser_patches() if ser_profile else _plain_patches()

    failures = []
    for name, anchor, repl in patches:
        n = src.count(anchor)
        if n != 1:
            failures.append(f"{name} anchor found {n}x (expected exactly 1)")
            print(f"[patch]   {name}: anchor count {n} — FAIL")
        else:
            src = src.replace(anchor, repl)
            print(f"[patch]   {name}: patched")

    if not ser_profile:
        print("[patch] NOTE: plain profile has no auto_emotion seam; the helium manager")
        print("[patch] runs and logs switches, but _emotion_id is not overridden — wire")
        print("[patch] _hemo.get_helium_emotion_manager().current_emotion_id() into your")
        print("[patch] expression controller where you consume the emotion id.")

    if failures:
        print("[patch] ABORT — anchor problems (the upstream repo changed?):")
        for f in failures:
            print(f"[patch]   - {f}")
        print("[patch] no files were modified.")
        return 2

    try:
        compile(src, str(server_path), "exec")
    except SyntaxError as exc:
        print(f"[patch] ABORT — patched file does not compile: {exc}")
        print("[patch] no files were modified.")
        return 3

    if not backup.exists():
        backup.write_text(server_path.read_text(encoding="utf-8"), encoding="utf-8")
    server_path.write_text(src, encoding="utf-8")
    print(f"[patch] OK — patched {server_path.name} (backup: {backup.name})")
    print("[patch] run with: --helium_emotion --helium_head_path helium_emotion_head_final.pt")
    print("[patch] (wire the matching HELIUM_ARGS into start_winner_live.sh — the")
    print("[patch]  streaming notebook's helium step does this automatically)")
    return 0


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 1
    server = Path(argv[1])
    if not server.exists():
        print(f"[patch] not found: {server}")
        return 1
    try:
        return patch(server)
    except SyntaxError as exc:
        print(f"[patch] ABORT — patched file does not compile: {exc}")
        print("[patch] no files were modified.")
        return 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

